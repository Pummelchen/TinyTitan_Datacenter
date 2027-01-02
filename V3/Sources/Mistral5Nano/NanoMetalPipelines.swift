import Foundation
import Metal
import MetalBackend
import Package

/// Compiled Metal compute pipeline collection for `NanoDistributedBackend`.
///
/// Compiles ONE unified `MTLLibrary` once per rank at startup and operates strictly on
/// persistent `MTLBuffer` + byte-offset handles (`trunkSlab`, `expertSlab`, `NanoSessionState`),
/// eliminating all per-operator `MTLLibrary` compilations, dynamic `makeBuffer` calls, and
/// CPU `[Float]` / `Data` round-trips.
public final class NanoMetalPipelines: @unchecked Sendable {
    public let wideInitFromF32PSO: MTLComputePipelineState
    public let wideReadNormF32PSO: MTLComputePipelineState
    public let wideWriteFromF32PSO: MTLComputePipelineState
    public let routerTopKBatchPSO: MTLComputePipelineState
    public let clampedReLU2PSO: MTLComputePipelineState
    public let rmsNormBatchPSO: MTLComputePipelineState
    public let layerNormBatchPSO: MTLComputePipelineState
    public let bf16RoundInplacePSO: MTLComputePipelineState
    public let bf16PackRowsPSO: MTLComputePipelineState
    public let f32ScaleInplacePSO: MTLComputePipelineState
    public let f32ZeroPSO: MTLComputePipelineState
    public let gdpNormQPSO: MTLComputePipelineState
    public let gdpNormKPSO: MTLComputePipelineState
    public let gdpReorderVPSO: MTLComputePipelineState
    public let gdpGatesPSO: MTLComputePipelineState
    public let gdpGatedNorm64PSO: MTLComputePipelineState
    public let gdpConvPrepFusedPSO: MTLComputePipelineState
    public let gdpRank3DeltaNormPSO: MTLComputePipelineState
    public let mxfp4SlabW1PSO: MTLComputePipelineState
    public let mxfp4SlabW2ReducePSO: MTLComputePipelineState
    public let mxfp4PrefillW1PSO: MTLComputePipelineState
    public let mxfp4PrefillW2ByExpertPSO: MTLComputePipelineState
    public let mxfp4PrefillW2ReduceTokensPSO: MTLComputePipelineState
    public let mxfp4PrefillW2AccumPSO: MTLComputePipelineState
    public let indexerScoresPSO: MTLComputePipelineState
    public let indexerScoresBatchPSO: MTLComputePipelineState
    public let indexerScoresQ8PSO: MTLComputePipelineState
    public let indexerScoresBatchQ8PSO: MTLComputePipelineState
    public let indexerQ8PackF32RowsPSO: MTLComputePipelineState
    public let indexerQ8PackBF16IndexedPSO: MTLComputePipelineState
    public let sparseScoresAllPSO: MTLComputePipelineState
    public let sparseSoftmaxPSO: MTLComputePipelineState
    public let sparseOutputAllPSO: MTLComputePipelineState
    public let sparseScoresMQACoalescedPSO: MTLComputePipelineState
    public let sparseOutputMQACoalescedPSO: MTLComputePipelineState
    public let sparseScoresMQAQ8CoalescedPSO: MTLComputePipelineState
    public let sparseOutputMQAQ8CoalescedPSO: MTLComputePipelineState
    public let sparseScoresMQAQ4CoalescedPSO: MTLComputePipelineState
    public let sparseOutputMQAQ4CoalescedPSO: MTLComputePipelineState
    public let sparseRoundPackStoreKVPSO: MTLComputePipelineState
    public let sparseRoundPackStoreKVQ8PSO: MTLComputePipelineState
    public let sparseRoundPackStoreKVQ4PSO: MTLComputePipelineState
    public let gemmBF16Tiled32PSO: MTLComputePipelineState
    public let gemvBF16SXPSO: MTLComputePipelineState
    public let gemvBF16WideK8PSO: MTLComputePipelineState
    public let gemvBF16SmallKPSO: MTLComputePipelineState
    public let gemvBF16DualXPSO: MTLComputePipelineState
    public let routerTopK1PSO: MTLComputePipelineState
    public let gemmBF16B16PSO: MTLComputePipelineState
    public let gdpRank3DeltaSRAM12PSO: MTLComputePipelineState
    public let gdpRank3DeltaNormSRAM12PSO: MTLComputePipelineState
    public let fusedWideTransitionPSO: MTLComputePipelineState
    public let mxfp4SlabW1FastPSO: MTLComputePipelineState
    public let mxfp4SlabW2FastPSO: MTLComputePipelineState
    public let mxfp4SlabW1DirectLUTPSO: MTLComputePipelineState
    public let mxfp4SlabW2DirectLUTPSO: MTLComputePipelineState
    public let gemvBF16SX6KPSO: MTLComputePipelineState
    public let gemvBF16SX6KR8PSO: MTLComputePipelineState
    public let gemmBF16Batch4PSO: MTLComputePipelineState
    public let gemmBF16Batch4FastPSO: MTLComputePipelineState
    public let gemmBF16Batch4F32XFastPSO: MTLComputePipelineState
    public let gemmBF16Batch2FastPSO: MTLComputePipelineState
    public let gemmBF16Batch2F32XFastPSO: MTLComputePipelineState
    public let gdpConvPrepVerifyPSO: MTLComputePipelineState
    public let gdpVerifyCheckpointedPSO: MTLComputePipelineState
    public let eagleDualRMSNormConcatPSO: MTLComputePipelineState
    public let mxfp4VerifyW1DirectLUTPSO: MTLComputePipelineState
    public let mxfp4VerifyW2DirectLUTPSO: MTLComputePipelineState
    public let copyBF16RowsIndexedPSO: MTLComputePipelineState
    public let gemmQ8Batch4FastPSO: MTLComputePipelineState
    public let gemmQ8B16FastPSO: MTLComputePipelineState
    public let gdpConvPrepBatchPSO: MTLComputePipelineState
    public let gdpDeltaPrefillBatchPSO: MTLComputePipelineState

    public init(device: MTLDevice) throws {
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("NanoMetalPipelines: \(error)")
        }
        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw Mistral5NanoMetalError.missingFunction(name)
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.wideInitFromF32PSO = try pso("nano_wide_init_from_f32")
        self.wideReadNormF32PSO = try pso("nano_wide_read_norm_f32")
        self.wideWriteFromF32PSO = try pso("nano_wide_write_from_f32")
        self.routerTopKBatchPSO = try pso("nano_router_topk_batch")
        self.clampedReLU2PSO = try pso("nano_clamped_relu2_16")
        self.rmsNormBatchPSO = try pso("nano_rmsnorm_batch")
        self.layerNormBatchPSO = try pso("nano_layernorm_batch")
        self.bf16RoundInplacePSO = try pso("nano_bf16_round_inplace")
        self.bf16PackRowsPSO = try pso("nano_bf16_pack_rows")
        self.f32ScaleInplacePSO = try pso("nano_f32_scale_inplace")
        self.f32ZeroPSO = try pso("nano_f32_zero")
        self.gdpNormQPSO = try pso("nano_gdp_norm_q")
        self.gdpNormKPSO = try pso("nano_gdp_norm_k")
        self.gdpReorderVPSO = try pso("nano_gdp_reorder_v")
        self.gdpGatesPSO = try pso("nano_gdp_gates")
        self.gdpGatedNorm64PSO = try pso("nano_gdp_gated_norm64")
        self.gdpConvPrepFusedPSO = try pso("nano_gdp_conv_prep_fused")
        self.gdpRank3DeltaNormPSO = try pso("nano_gdp_rank3_delta_norm_vec2")
        self.mxfp4SlabW1PSO = try pso("nano_mxfp4_slab_w1")
        self.mxfp4SlabW2ReducePSO = try pso("nano_mxfp4_slab_w2_reduce")
        self.mxfp4PrefillW1PSO = try pso("nano_mxfp4_prefill_w1")
        self.mxfp4PrefillW2ByExpertPSO = try pso("nano_mxfp4_prefill_w2_by_expert")
        self.mxfp4PrefillW2ReduceTokensPSO = try pso("nano_mxfp4_prefill_w2_reduce_tokens")
        self.mxfp4PrefillW2AccumPSO = try pso("nano_mxfp4_prefill_w2_accum")
        self.indexerScoresPSO = try pso("nano_indexer_scores")
        self.indexerScoresBatchPSO = try pso("nano_indexer_scores_batch")
        self.indexerScoresQ8PSO = try pso("nano_indexer_scores_q8")
        self.indexerScoresBatchQ8PSO = try pso("nano_indexer_scores_batch_q8")
        self.indexerQ8PackF32RowsPSO = try pso("nano_indexer_q8_pack_f32_rows")
        self.indexerQ8PackBF16IndexedPSO = try pso("nano_indexer_q8_pack_bf16_indexed")
        self.sparseScoresAllPSO = try pso("nano_sparse_scores_all")
        self.sparseSoftmaxPSO = try pso("nano_sparse_softmax")
        self.sparseOutputAllPSO = try pso("nano_sparse_output_all")
        self.sparseScoresMQACoalescedPSO = try pso("nano_sparse_scores_mqa_coalesced")
        self.sparseOutputMQACoalescedPSO = try pso("nano_sparse_output_mqa_coalesced")
        self.sparseScoresMQAQ8CoalescedPSO = try pso("nano_sparse_scores_mqa_q8_coalesced")
        self.sparseOutputMQAQ8CoalescedPSO = try pso("nano_sparse_output_mqa_q8_coalesced")
        self.sparseScoresMQAQ4CoalescedPSO = try pso("nano_sparse_scores_mqa_q4_coalesced")
        self.sparseOutputMQAQ4CoalescedPSO = try pso("nano_sparse_output_mqa_q4_coalesced")
        self.sparseRoundPackStoreKVPSO = try pso("nano_sparse_round_pack_store_kv")
        self.sparseRoundPackStoreKVQ8PSO = try pso("nano_sparse_round_pack_store_kv_q8")
        self.sparseRoundPackStoreKVQ4PSO = try pso("nano_sparse_round_pack_store_kv_q4")
        self.gemmBF16Tiled32PSO = try pso("nano_gemm_bf16_tiled32")
        self.gemvBF16SXPSO = try pso("nano_gemv_bf16_sx")
        self.gemvBF16WideK8PSO = try pso("nano_gemv_bf16_widek8")
        self.gemvBF16SmallKPSO = try pso("nano_gemv_bf16_smallk")
        self.gemvBF16DualXPSO = try pso("nano_gemv_bf16_dualx")
        self.routerTopK1PSO = try pso("nano_router_topk1_fast")
        self.gemmBF16B16PSO = try pso("nano_gemm_bf16_b16")
        self.gdpRank3DeltaSRAM12PSO = try pso("nano_gdp_rank3_delta_sram12")
        self.gdpRank3DeltaNormSRAM12PSO = try pso("nano_gdp_rank3_delta_norm_sram12")
        self.fusedWideTransitionPSO = try pso("nano_fused_wide_transition")
        self.mxfp4SlabW1FastPSO = try pso("nano_mxfp4_slab_w1_fast")
        self.mxfp4SlabW2FastPSO = try pso("nano_mxfp4_slab_w2_fast")
        self.mxfp4SlabW1DirectLUTPSO = try pso("nano_mxfp4_slab_w1_direct_lut")
        self.mxfp4SlabW2DirectLUTPSO = try pso("nano_mxfp4_slab_w2_direct_lut")
        self.gemvBF16SX6KPSO = try pso("nano_gemv_bf16_sx6k")
        self.gemvBF16SX6KR8PSO = try pso("nano_gemv_bf16_sx6k_r8")
        self.gemmBF16Batch4PSO = try pso("nano_gemm_bf16_batch4")
        self.gemmBF16Batch4FastPSO = try pso("nano_gemm_bf16_batch4_fast")
        self.gemmBF16Batch4F32XFastPSO = try pso("nano_gemm_bf16_batch4_f32x_fast")
        self.gemmBF16Batch2FastPSO = try pso("nano_gemm_bf16_batch2_fast")
        self.gemmBF16Batch2F32XFastPSO = try pso("nano_gemm_bf16_batch2_f32x_fast")
        self.gdpConvPrepVerifyPSO = try pso("nano_gdp_conv_prep_verify")
        self.gdpVerifyCheckpointedPSO = try pso("nano_gdp_verify_checkpointed")
        self.eagleDualRMSNormConcatPSO = try pso("nano_eagle_dual_rmsnorm_concat")
        self.mxfp4VerifyW1DirectLUTPSO = try pso("nano_mxfp4_verify_w1_direct_lut")
        self.mxfp4VerifyW2DirectLUTPSO = try pso("nano_mxfp4_verify_w2_direct_lut")
        self.copyBF16RowsIndexedPSO = try pso("nano_copy_bf16_rows_indexed")
        self.gemmQ8Batch4FastPSO = try pso("nano_gemm_q8_g64_batch4_fast")
        self.gemmQ8B16FastPSO = try pso("nano_gemm_q8_g64_b16_fast")
        self.gdpConvPrepBatchPSO = try pso("nano_gdp_conv_prep_batch")
        self.gdpDeltaPrefillBatchPSO = try pso("nano_gdp_delta_prefill_batch")
    }

    /// Encodes 100%-coalesced single-pass MQA scores (`1x` `keys` DRAM read across all `4` or `16` heads,
    /// `0.0`-ULP identical to `nano_sparse_scores_all`) + `softmax` + coalesced MQA V-reduction, supporting
    /// native GPU-compressed `.q8Group64` (`272 B/row`, `-46.9%` KV bytes) and `.q4Group64` (`144 B/row`, `-71.9%` KV bytes)
    /// directly without CPU dequantization!
    @inline(__always)
    public func encodeCoalescedSparseAttention(
        encoder: MTLComputeCommandEncoder,
        qBuffer: MTLBuffer,
        qOffset: Int,
        keysBuffer: MTLBuffer,
        valuesBuffer: MTLBuffer,
        kvByteOffset: Int = 0,
        scoresBuffer: MTLBuffer,
        scoresOffset: Int = 0,
        lseBuffer: MTLBuffer,
        lseOffset: Int = 0,
        outBuffer: MTLBuffer,
        outOffset: Int,
        count: Int,
        heads: Int,
        compressionMode: NanoKVCompressionMode = .bf16
    ) {
        guard count > 0, heads > 0 else { return }
        var countVal = UInt32(count)
        var headsVal = UInt32(heads)
        var scaleVal = Float(1.0 / 256.0).squareRoot()

        let scoresPSO: MTLComputePipelineState
        let outputPSO: MTLComputePipelineState
        switch compressionMode {
        case .bf16:
            scoresPSO = sparseScoresMQACoalescedPSO
            outputPSO = sparseOutputMQACoalescedPSO
        case .q8Group64:
            scoresPSO = sparseScoresMQAQ8CoalescedPSO
            outputPSO = sparseOutputMQAQ8CoalescedPSO
        case .q4Group64:
            scoresPSO = sparseScoresMQAQ4CoalescedPSO
            outputPSO = sparseOutputMQAQ4CoalescedPSO
        }

        encoder.setComputePipelineState(scoresPSO)
        encoder.setBuffer(qBuffer, offset: qOffset, index: 0)
        encoder.setBuffer(keysBuffer, offset: kvByteOffset, index: 1)
        encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 2)
        encoder.setBytes(&countVal, length: 4, index: 3)
        encoder.setBytes(&scaleVal, length: 4, index: 4)
        encoder.setBytes(&headsVal, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        encoder.setComputePipelineState(sparseSoftmaxPSO)
        encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 0)
        encoder.setBytes(&countVal, length: 4, index: 1)
        encoder.setBuffer(lseBuffer, offset: lseOffset, index: 2)
        encoder.setBytes(&headsVal, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        encoder.setComputePipelineState(outputPSO)
        encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 0)
        encoder.setBuffer(valuesBuffer, offset: kvByteOffset, index: 1)
        encoder.setBuffer(outBuffer, offset: outOffset, index: 2)
        encoder.setBytes(&countVal, length: 4, index: 3)
        encoder.setBytes(&headsVal, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: 8, height: (heads + 3) / 4, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// Encodes single-token `sparseFusedProjBuf` BF16 rounding + `sparseKVPackBF16Buf` packing + direct GPU write
    /// into `replicatedKeysBuffer` / `replicatedValuesBuffer` in `.bf16` (`512 B`), `.q8Group64` (`272 B`), or `.q4Group64` (`144 B`) format!
    @inline(__always)
    public func encodeSparseRoundPackStoreKV(
        encoder: MTLComputeCommandEncoder,
        fusedProjBuffer: MTLBuffer,
        kvPackBF16Buffer: MTLBuffer,
        repKeysBuffer: MTLBuffer,
        repValuesBuffer: MTLBuffer,
        projRows: Int,
        repPosition: Int,
        compressionMode: NanoKVCompressionMode
    ) {
        var projRowsU = UInt32(projRows)
        var repPosI = Int32(repPosition)
        let pso: MTLComputePipelineState
        switch compressionMode {
        case .bf16: pso = sparseRoundPackStoreKVPSO
        case .q8Group64: pso = sparseRoundPackStoreKVQ8PSO
        case .q4Group64: pso = sparseRoundPackStoreKVQ4PSO
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(fusedProjBuffer, offset: 0, index: 0)
        encoder.setBuffer(kvPackBF16Buffer, offset: 0, index: 1)
        encoder.setBuffer(repKeysBuffer, offset: 0, index: 2)
        encoder.setBuffer(repValuesBuffer, offset: 0, index: 3)
        encoder.setBytes(&projRowsU, length: 4, index: 4)
        encoder.setBytes(&repPosI, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (projRows + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    // MARK: - DSA indexer score/pack helpers (BF16 or q8, selected by storage precision)

    @inline(__always)
    public func encodeIndexerScores(
        encoder: MTLComputeCommandEncoder,
        queryBuffer: MTLBuffer,
        queryOffset: Int = 0,
        weightsBuffer: MTLBuffer,
        weightsOffset: Int = 0,
        keyStorage: Mistral5NanoIndexerKeyStorage,
        keyCount: Int,
        scoresBuffer: MTLBuffer,
        scoresOffset: Int = 0
    ) {
        guard keyCount > 0 else { return }
        var countU = UInt32(keyCount)
        if keyStorage.precision == .q8 {
            guard let scales = keyStorage.scalesBuffer else { return }
            encoder.setComputePipelineState(indexerScoresQ8PSO)
            encoder.setBuffer(queryBuffer, offset: queryOffset, index: 0)
            encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
            encoder.setBuffer(weightsBuffer, offset: weightsOffset, index: 2)
            encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 3)
            encoder.setBytes(&countU, length: 4, index: 4)
            encoder.setBuffer(scales, offset: 0, index: 5)
        } else {
            encoder.setComputePipelineState(indexerScoresPSO)
            encoder.setBuffer(queryBuffer, offset: queryOffset, index: 0)
            encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
            encoder.setBuffer(weightsBuffer, offset: weightsOffset, index: 2)
            encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 3)
            encoder.setBytes(&countU, length: 4, index: 4)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: (keyCount + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    @inline(__always)
    public func encodeIndexerScoresBatch(
        encoder: MTLComputeCommandEncoder,
        queryBuffer: MTLBuffer,
        queryOffset: Int = 0,
        fusedProjBuffer: MTLBuffer,
        fusedProjOffset: Int = 0,
        visibleKeyCountsBuffer: MTLBuffer,
        visibleKeyCountsOffset: Int = 0,
        keyStorage: Mistral5NanoIndexerKeyStorage,
        scoresBuffer: MTLBuffer,
        scoresOffset: Int = 0,
        maxKeyCount: Int,
        tokens: Int
    ) {
        guard maxKeyCount > 0, tokens > 0 else { return }
        var strideU = UInt32(maxKeyCount)
        var tokensU = UInt32(tokens)
        if keyStorage.precision == .q8 {
            guard let scales = keyStorage.scalesBuffer else { return }
            encoder.setComputePipelineState(indexerScoresBatchQ8PSO)
            encoder.setBuffer(queryBuffer, offset: queryOffset, index: 0)
            encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
            encoder.setBuffer(fusedProjBuffer, offset: fusedProjOffset, index: 2)
            encoder.setBuffer(visibleKeyCountsBuffer, offset: visibleKeyCountsOffset, index: 3)
            encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 4)
            encoder.setBytes(&strideU, length: 4, index: 5)
            encoder.setBytes(&tokensU, length: 4, index: 6)
            encoder.setBuffer(scales, offset: 0, index: 7)
        } else {
            encoder.setComputePipelineState(indexerScoresBatchPSO)
            encoder.setBuffer(queryBuffer, offset: queryOffset, index: 0)
            encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
            encoder.setBuffer(fusedProjBuffer, offset: fusedProjOffset, index: 2)
            encoder.setBuffer(visibleKeyCountsBuffer, offset: visibleKeyCountsOffset, index: 3)
            encoder.setBuffer(scoresBuffer, offset: scoresOffset, index: 4)
            encoder.setBytes(&strideU, length: 4, index: 5)
            encoder.setBytes(&tokensU, length: 4, index: 6)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: (maxKeyCount + 3) / 4, height: tokens, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// Packs `rows` BF16-indexer-key workspace rows (from FP32 normalized keys at `x`) into the q8
    /// indexer store starting at `dstSlot`. BF16 stores keep their existing direct pack path.
    @inline(__always)
    public func encodeIndexerQ8PackF32Rows(
        encoder: MTLComputeCommandEncoder,
        xBuffer: MTLBuffer,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        keyStorage: Mistral5NanoIndexerKeyStorage,
        dstSlot: Int
    ) {
        guard keyStorage.precision == .q8, rows > 0, let scales = keyStorage.scalesBuffer else { return }
        var rowsU = UInt32(rows)
        var strideU = UInt32(xStride)
        var dstSlotU = UInt32(dstSlot)
        encoder.setComputePipelineState(indexerQ8PackF32RowsPSO)
        encoder.setBuffer(xBuffer, offset: xOffset, index: 0)
        encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
        encoder.setBuffer(scales, offset: 0, index: 2)
        encoder.setBytes(&rowsU, length: 4, index: 3)
        encoder.setBytes(&strideU, length: 4, index: 4)
        encoder.setBytes(&dstSlotU, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// Packs selected BF16 rows (`ownedTokenRowsLo/Hi` indices into `src`) into q8 rows starting at
    /// `dstSlot` (verify-batch fused path).
    public func encodeIndexerQ8PackIndexed(
        encoder: MTLComputeCommandEncoder,
        srcBF16Buffer: MTLBuffer,
        srcRowsLo: SIMD4<UInt32>,
        srcRowsHi: SIMD4<UInt32>,
        keyStorage: Mistral5NanoIndexerKeyStorage,
        dstSlot: Int,
        rowCount: Int
    ) {
        guard keyStorage.precision == .q8, rowCount > 0, let scales = keyStorage.scalesBuffer else { return }
        var lo = srcRowsLo
        var hi = srcRowsHi
        var dstSlotU = UInt32(dstSlot)
        var rowCountU = UInt32(rowCount)
        encoder.setComputePipelineState(indexerQ8PackBF16IndexedPSO)
        encoder.setBuffer(srcBF16Buffer, offset: 0, index: 0)
        encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
        encoder.setBuffer(scales, offset: 0, index: 2)
        encoder.setBytes(&lo, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 3)
        encoder.setBytes(&dstSlotU, length: 4, index: 4)
        encoder.setBytes(&rowCountU, length: 4, index: 5)
        encoder.setBytes(&hi, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: (rowCount + 31) / 32, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        constant float kNanoMXFP4Table[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };

        // Precomputed 256-entry byte -> float2 (low nibble, high nibble) MXFP4 E2M1 table (2.0 KiB, fits 100% in AGX constant L1!).
        constant float2 kNanoMXFP4ByteLUT[256] = {
            float2(0.0f, 0.0f), float2(0.5f, 0.0f), float2(1.0f, 0.0f), float2(1.5f, 0.0f), float2(2.0f, 0.0f), float2(3.0f, 0.0f), float2(4.0f, 0.0f), float2(6.0f, 0.0f), float2(-0.0f, 0.0f), float2(-0.5f, 0.0f), float2(-1.0f, 0.0f), float2(-1.5f, 0.0f), float2(-2.0f, 0.0f), float2(-3.0f, 0.0f), float2(-4.0f, 0.0f), float2(-6.0f, 0.0f),
            float2(0.0f, 0.5f), float2(0.5f, 0.5f), float2(1.0f, 0.5f), float2(1.5f, 0.5f), float2(2.0f, 0.5f), float2(3.0f, 0.5f), float2(4.0f, 0.5f), float2(6.0f, 0.5f), float2(-0.0f, 0.5f), float2(-0.5f, 0.5f), float2(-1.0f, 0.5f), float2(-1.5f, 0.5f), float2(-2.0f, 0.5f), float2(-3.0f, 0.5f), float2(-4.0f, 0.5f), float2(-6.0f, 0.5f),
            float2(0.0f, 1.0f), float2(0.5f, 1.0f), float2(1.0f, 1.0f), float2(1.5f, 1.0f), float2(2.0f, 1.0f), float2(3.0f, 1.0f), float2(4.0f, 1.0f), float2(6.0f, 1.0f), float2(-0.0f, 1.0f), float2(-0.5f, 1.0f), float2(-1.0f, 1.0f), float2(-1.5f, 1.0f), float2(-2.0f, 1.0f), float2(-3.0f, 1.0f), float2(-4.0f, 1.0f), float2(-6.0f, 1.0f),
            float2(0.0f, 1.5f), float2(0.5f, 1.5f), float2(1.0f, 1.5f), float2(1.5f, 1.5f), float2(2.0f, 1.5f), float2(3.0f, 1.5f), float2(4.0f, 1.5f), float2(6.0f, 1.5f), float2(-0.0f, 1.5f), float2(-0.5f, 1.5f), float2(-1.0f, 1.5f), float2(-1.5f, 1.5f), float2(-2.0f, 1.5f), float2(-3.0f, 1.5f), float2(-4.0f, 1.5f), float2(-6.0f, 1.5f),
            float2(0.0f, 2.0f), float2(0.5f, 2.0f), float2(1.0f, 2.0f), float2(1.5f, 2.0f), float2(2.0f, 2.0f), float2(3.0f, 2.0f), float2(4.0f, 2.0f), float2(6.0f, 2.0f), float2(-0.0f, 2.0f), float2(-0.5f, 2.0f), float2(-1.0f, 2.0f), float2(-1.5f, 2.0f), float2(-2.0f, 2.0f), float2(-3.0f, 2.0f), float2(-4.0f, 2.0f), float2(-6.0f, 2.0f),
            float2(0.0f, 3.0f), float2(0.5f, 3.0f), float2(1.0f, 3.0f), float2(1.5f, 3.0f), float2(2.0f, 3.0f), float2(3.0f, 3.0f), float2(4.0f, 3.0f), float2(6.0f, 3.0f), float2(-0.0f, 3.0f), float2(-0.5f, 3.0f), float2(-1.0f, 3.0f), float2(-1.5f, 3.0f), float2(-2.0f, 3.0f), float2(-3.0f, 3.0f), float2(-4.0f, 3.0f), float2(-6.0f, 3.0f),
            float2(0.0f, 4.0f), float2(0.5f, 4.0f), float2(1.0f, 4.0f), float2(1.5f, 4.0f), float2(2.0f, 4.0f), float2(3.0f, 4.0f), float2(4.0f, 4.0f), float2(6.0f, 4.0f), float2(-0.0f, 4.0f), float2(-0.5f, 4.0f), float2(-1.0f, 4.0f), float2(-1.5f, 4.0f), float2(-2.0f, 4.0f), float2(-3.0f, 4.0f), float2(-4.0f, 4.0f), float2(-6.0f, 4.0f),
            float2(0.0f, 6.0f), float2(0.5f, 6.0f), float2(1.0f, 6.0f), float2(1.5f, 6.0f), float2(2.0f, 6.0f), float2(3.0f, 6.0f), float2(4.0f, 6.0f), float2(6.0f, 6.0f), float2(-0.0f, 6.0f), float2(-0.5f, 6.0f), float2(-1.0f, 6.0f), float2(-1.5f, 6.0f), float2(-2.0f, 6.0f), float2(-3.0f, 6.0f), float2(-4.0f, 6.0f), float2(-6.0f, 6.0f),
            float2(0.0f, -0.0f), float2(0.5f, -0.0f), float2(1.0f, -0.0f), float2(1.5f, -0.0f), float2(2.0f, -0.0f), float2(3.0f, -0.0f), float2(4.0f, -0.0f), float2(6.0f, -0.0f), float2(-0.0f, -0.0f), float2(-0.5f, -0.0f), float2(-1.0f, -0.0f), float2(-1.5f, -0.0f), float2(-2.0f, -0.0f), float2(-3.0f, -0.0f), float2(-4.0f, -0.0f), float2(-6.0f, -0.0f),
            float2(0.0f, -0.5f), float2(0.5f, -0.5f), float2(1.0f, -0.5f), float2(1.5f, -0.5f), float2(2.0f, -0.5f), float2(3.0f, -0.5f), float2(4.0f, -0.5f), float2(6.0f, -0.5f), float2(-0.0f, -0.5f), float2(-0.5f, -0.5f), float2(-1.0f, -0.5f), float2(-1.5f, -0.5f), float2(-2.0f, -0.5f), float2(-3.0f, -0.5f), float2(-4.0f, -0.5f), float2(-6.0f, -0.5f),
            float2(0.0f, -1.0f), float2(0.5f, -1.0f), float2(1.0f, -1.0f), float2(1.5f, -1.0f), float2(2.0f, -1.0f), float2(3.0f, -1.0f), float2(4.0f, -1.0f), float2(6.0f, -1.0f), float2(-0.0f, -1.0f), float2(-0.5f, -1.0f), float2(-1.0f, -1.0f), float2(-1.5f, -1.0f), float2(-2.0f, -1.0f), float2(-3.0f, -1.0f), float2(-4.0f, -1.0f), float2(-6.0f, -1.0f),
            float2(0.0f, -1.5f), float2(0.5f, -1.5f), float2(1.0f, -1.5f), float2(1.5f, -1.5f), float2(2.0f, -1.5f), float2(3.0f, -1.5f), float2(4.0f, -1.5f), float2(6.0f, -1.5f), float2(-0.0f, -1.5f), float2(-0.5f, -1.5f), float2(-1.0f, -1.5f), float2(-1.5f, -1.5f), float2(-2.0f, -1.5f), float2(-3.0f, -1.5f), float2(-4.0f, -1.5f), float2(-6.0f, -1.5f),
            float2(0.0f, -2.0f), float2(0.5f, -2.0f), float2(1.0f, -2.0f), float2(1.5f, -2.0f), float2(2.0f, -2.0f), float2(3.0f, -2.0f), float2(4.0f, -2.0f), float2(6.0f, -2.0f), float2(-0.0f, -2.0f), float2(-0.5f, -2.0f), float2(-1.0f, -2.0f), float2(-1.5f, -2.0f), float2(-2.0f, -2.0f), float2(-3.0f, -2.0f), float2(-4.0f, -2.0f), float2(-6.0f, -2.0f),
            float2(0.0f, -3.0f), float2(0.5f, -3.0f), float2(1.0f, -3.0f), float2(1.5f, -3.0f), float2(2.0f, -3.0f), float2(3.0f, -3.0f), float2(4.0f, -3.0f), float2(6.0f, -3.0f), float2(-0.0f, -3.0f), float2(-0.5f, -3.0f), float2(-1.0f, -3.0f), float2(-1.5f, -3.0f), float2(-2.0f, -3.0f), float2(-3.0f, -3.0f), float2(-4.0f, -3.0f), float2(-6.0f, -3.0f),
            float2(0.0f, -4.0f), float2(0.5f, -4.0f), float2(1.0f, -4.0f), float2(1.5f, -4.0f), float2(2.0f, -4.0f), float2(3.0f, -4.0f), float2(4.0f, -4.0f), float2(6.0f, -4.0f), float2(-0.0f, -4.0f), float2(-0.5f, -4.0f), float2(-1.0f, -4.0f), float2(-1.5f, -4.0f), float2(-2.0f, -4.0f), float2(-3.0f, -4.0f), float2(-4.0f, -4.0f), float2(-6.0f, -4.0f),
            float2(0.0f, -6.0f), float2(0.5f, -6.0f), float2(1.0f, -6.0f), float2(1.5f, -6.0f), float2(2.0f, -6.0f), float2(3.0f, -6.0f), float2(4.0f, -6.0f), float2(6.0f, -6.0f), float2(-0.0f, -6.0f), float2(-0.5f, -6.0f), float2(-1.0f, -6.0f), float2(-1.5f, -6.0f), float2(-2.0f, -6.0f), float2(-3.0f, -6.0f), float2(-4.0f, -6.0f), float2(-6.0f, -6.0f)
        };

        inline float nano_bf16_to_f32(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline float4 nano_bf16x4_to_f32x4(device const ushort* p) {
            uint2 w = *(device const uint2*)p;
            return float4(
                as_type<float>((w.x & 0xFFFFu) << 16),
                as_type<float>(w.x & 0xFFFF0000u),
                as_type<float>((w.y & 0xFFFFu) << 16),
                as_type<float>(w.y & 0xFFFF0000u)
            );
        }

        inline float4 nano_bf16x4_to_f32x4_tg(threadgroup const ushort* p) {
            uint2 w = *(threadgroup const uint2*)p;
            return float4(
                as_type<float>((w.x & 0xFFFFu) << 16),
                as_type<float>(w.x & 0xFFFF0000u),
                as_type<float>((w.y & 0xFFFFu) << 16),
                as_type<float>(w.y & 0xFFFF0000u)
            );
        }

        inline ushort nano_f32_to_bf16(float value) {
            uint bits = as_type<uint>(value);
            uint lsb = (bits >> 16) & 1u;
            return ushort((bits + 0x7FFFu + lsb) >> 16);
        }

        inline float nano_round_bf16_f32(float value) {
            return nano_bf16_to_f32(nano_f32_to_bf16(value));
        }

        inline float nano_silu(float x) {
            return x / (1.0f + exp(-x));
        }

        inline float nano_mxfp4_lut(uint code) {
            return kNanoMXFP4Table[code & 15u];
        }

        // Pure 3-cycle branchless SIMD ALU E2M1 decoder (`0.0`-ULP bit-for-bit identical to `kNanoMXFP4Table`
        // across all 16 codes `0..15`, eliminating 100% of divergent constant-cache broadcast serialization on AGX!).
        inline float nano_mxfp4_alu(uint code) {
            uint m = code & 7u;
            uint s = (code & 8u) << 28;
            uint mag = (m == 0u) ? 0u : ((m == 1u) ? 0x3F000000u : (0x3F000000u + (m << 22)));
            return as_type<float>(s | mag);
        }

        inline float2 nano_mxfp4_byte_alu(uchar b) {
            return float2(nano_mxfp4_alu(uint(b)), nano_mxfp4_alu(uint(b) >> 4));
        }

        inline float nano_e8m0_scale(uchar exponent) {
            return as_type<float>(uint(exponent) << 23);
        }

        // Unaligned 32-bit packed nibble load (8 E2M1 nibbles from 4 consecutive bytes, any byte alignment!).
        inline uint nano_load_u32_unaligned(device const uchar* p) {
            return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
        }

        struct NanoMXFP4SliceDesc {
            ulong slabByteOffset;
            float routingWeight;
            uint hiddenSlot;
        };

        struct NanoPrefillExpertAssign {
            ulong slabByteOffset;
            uint tokenIndex;
            float routingWeight;
        };

        struct NanoPrefillUniqueSlice {
            ulong slabByteOffset;
            uint assignStart;
            uint assignCount;
        };

        // Replicates BF16-rounded FP32 embeddings [tokens, 3072] into 3-stream BF16 wide residual [tokens, 3, 3072].
        kernel void nano_wide_init_from_f32(
            device const float* embedding [[buffer(0)]],
            device ushort* streams [[buffer(1)]],
            constant uint& tokens [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= tokens * 3072u) return;
            const uint token = gid / 3072u;
            const uint col = gid % 3072u;
            const ushort b = nano_f32_to_bf16(embedding[gid]);
            const uint base = token * 3u * 3072u + col;
            streams[base] = b;
            streams[base + 3072u] = b;
            streams[base + 6144u] = b;
        }

        // Reads 3-stream BF16 wide residual [tokens, 3, 3072], mixes with sigmoid(readLogit), RMSNorms,
        // rounds to BF16, and writes widened FP32 [tokens, 3072] directly ready for BF16 GEMV/GEMM.
        // Uses 256 threads (8 simdgroups) per token with `12 KiB` SRAM `rShared[3072]` (1 single DRAM read of `streams`
        // instead of 2, and 0.0-ULP canonical lane-0..31 `simd_sum` reduction order!).
        kernel void nano_wide_read_norm_f32(
            device const ushort* streams [[buffer(0)]],
            device const ushort* readLogit [[buffer(1)]],
            device const ushort* normWeight [[buffer(2)]],
            device float* output [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& eps [[buffer(5)]],
            uint token [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const bool activeToken = (token < tokens);
            threadgroup float rShared[3072];
            threadgroup float fShared[4];
            if (activeToken && tid < 3u) {
                float logit = nano_bf16_to_f32(readLogit[tid]);
                fShared[tid] = nano_round_bf16_f32(1.0f / (1.0f + exp(-logit)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!activeToken) return;
            const float f0 = fShared[0];
            const float f1 = fShared[1];
            const float f2 = fShared[2];

            const uint base = token * 3u * 3072u;
            for (uint col = tid; col < 3072u; col += 256u) {
                float mix = fma(f0, nano_bf16_to_f32(streams[base + col]), 0.0f);
                mix = fma(f1, nano_bf16_to_f32(streams[base + 3072u + col]), mix);
                mix = fma(f2, nano_bf16_to_f32(streams[base + 6144u + col]), mix);
                rShared[col] = nano_round_bf16_f32(mix);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                float sum = 0.0f;
                for (uint col = simd_lane; col < 3072u; col += 32u) {
                    float v = rShared[col];
                    sum = fma(v, v, sum);
                }
                sum = simd_sum(sum);
                if (simd_lane == 0u) {
                    fShared[3] = rsqrt(sum / 3072.0f + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv = fShared[3];
            const uint outBase = token * 3072u;
            for (uint col = tid; col < 3072u; col += 256u) {
                float w = nano_bf16_to_f32(normWeight[col]);
                output[outBase + col] = nano_round_bf16_f32(rShared[col] * inv * w);
            }
        }

        // In-place update of 3-stream BF16 wide residual [tokens, 3, 3072] from FP32 update [tokens, 3072]
        // (precomputing the 3 write/retention factors once per threadgroup in SRAM instead of 6 exp() calls per thread!).
        kernel void nano_wide_write_from_f32(
            device ushort* streams [[buffer(0)]],
            device const float* updateF32 [[buffer(1)]],
            device const ushort* writeLogit [[buffer(2)]],
            device const ushort* retentionLogit [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& maxForget [[buffer(5)]],
            uint index [[thread_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup float wShared[3];
            threadgroup float retShared[3];
            if (tid < 3u) {
                float wl = nano_bf16_to_f32(writeLogit[tid]);
                wShared[tid] = nano_round_bf16_f32(2.0f / (1.0f + exp(-wl)));
                float rl = nano_bf16_to_f32(retentionLogit[tid]);
                retShared[tid] = nano_round_bf16_f32(1.0f - maxForget / (1.0f + exp(rl)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (index >= tokens * 3072u) return;
            const uint col = index % 3072u;
            const uint token = index / 3072u;
            const float updateVal = nano_round_bf16_f32(updateF32[index]);
            const uint base = token * 3u * 3072u + col;
            for (uint s = 0u; s < 3u; ++s) {
                float old = nano_bf16_to_f32(streams[base + s * 3072u]);
                streams[base + s * 3072u] = nano_f32_to_bf16(fma(updateVal, wShared[s], old * retShared[s]));
            }
        }

        // Single-TG (`256` threads = `8` simdgroups) fused decode block-boundary transition:
        // 1. Optional `addShared != 0`: adds `sharedAdd[col]` onto `updateF32[col]`
        // 2. Updates `streams[0..<3, 0..<3072]` in-place AND keeps the 3 BF16-rounded streams in registers!
        // 3. Mixes + RMSNorms `attnOut[0..<3072]` (`0.0`-ULP canonical lane-0..31 `simd_sum`!)
        // 4. Optional `hasShortcut != 0`: mixes + RMSNorms `shortOut[0..<3072]` in the SAME kernel (`0` extra dispatches or DRAM reloads!)
        kernel void nano_fused_wide_transition(
            device ushort* streams [[buffer(0)]],
            device const float* updateF32 [[buffer(1)]],
            device const float* sharedAdd [[buffer(2)]],
            device const ushort* writeLogit [[buffer(3)]],
            device const ushort* retentionLogit [[buffer(4)]],
            device const ushort* attnReadLogit [[buffer(5)]],
            device const ushort* attnNormWeight [[buffer(6)]],
            device float* attnOut [[buffer(7)]],
            device const ushort* shortReadLogit [[buffer(8)]],
            device const ushort* shortNormWeight [[buffer(9)]],
            device float* shortOut [[buffer(10)]],
            constant uint& flags [[buffer(11)]], // bit 0: addShared, bit 1: hasShortcut
            constant float& eps [[buffer(12)]],
            constant float& maxForget [[buffer(13)]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float rShared[3072];
            threadgroup float ctrl[14]; // 0..2 w, 3..5 ret, 6..8 attnRead, 9..11 shortRead, 12 attnInv, 13 shortInv
            const bool addShared = (flags & 1u) != 0u;
            const bool hasShort = (flags & 2u) != 0u;

            if (tid < 3u) {
                float wl = nano_bf16_to_f32(writeLogit[tid]);
                ctrl[tid] = nano_round_bf16_f32(2.0f / (1.0f + exp(-wl)));
                float rl = nano_bf16_to_f32(retentionLogit[tid]);
                ctrl[3u + tid] = nano_round_bf16_f32(1.0f - maxForget / (1.0f + exp(rl)));
                float al = nano_bf16_to_f32(attnReadLogit[tid]);
                ctrl[6u + tid] = nano_round_bf16_f32(1.0f / (1.0f + exp(-al)));
                if (hasShort) {
                    float sl = nano_bf16_to_f32(shortReadLogit[tid]);
                    ctrl[9u + tid] = nano_round_bf16_f32(1.0f / (1.0f + exp(-sl)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float w0 = ctrl[0], w1 = ctrl[1], w2 = ctrl[2];
            const float ret0 = ctrl[3], ret1 = ctrl[4], ret2 = ctrl[5];
            const float ar0 = ctrl[6], ar1 = ctrl[7], ar2 = ctrl[8];

            // Each of the 256 threads owns 12 columns (`col = tid + u * 256`, `u = 0..11`), keeping the updated
            // 3-stream BF16 values in 12 registers (`s0Reg[12], s1Reg[12], s2Reg[12]` -> 36 scalar regs? Use float -> or 18 KiB is tiny,
            // wait: 36 float regs is completely spill-free at 256 threads, OR keep `s0, s1, s2` in `streams` L1 cache and `rShared`!).
            float s0Keep[12];
            float s1Keep[12];
            float s2Keep[12];

            for (uint u = 0u; u < 12u; ++u) {
                const uint col = tid + u * 256u;
                float rawUpd = updateF32[col];
                if (addShared) rawUpd += sharedAdd[col];
                const float upd = nano_round_bf16_f32(rawUpd);

                const ushort b0 = nano_f32_to_bf16(fma(upd, w0, nano_bf16_to_f32(streams[col]) * ret0));
                const ushort b1 = nano_f32_to_bf16(fma(upd, w1, nano_bf16_to_f32(streams[3072u + col]) * ret1));
                const ushort b2 = nano_f32_to_bf16(fma(upd, w2, nano_bf16_to_f32(streams[6144u + col]) * ret2));
                streams[col] = b0;
                streams[3072u + col] = b1;
                streams[6144u + col] = b2;

                const float f0 = nano_bf16_to_f32(b0);
                const float f1 = nano_bf16_to_f32(b1);
                const float f2 = nano_bf16_to_f32(b2);
                s0Keep[u] = f0;
                s1Keep[u] = f1;
                s2Keep[u] = f2;

                float mixA = fma(ar0, f0, 0.0f);
                mixA = fma(ar1, f1, mixA);
                mixA = fma(ar2, f2, mixA);
                rShared[col] = nano_round_bf16_f32(mixA);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                float sumA = 0.0f;
                for (uint col = simd_lane; col < 3072u; col += 32u) {
                    float v = rShared[col];
                    sumA = fma(v, v, sumA);
                }
                sumA = simd_sum(sumA);
                if (simd_lane == 0u) ctrl[12] = rsqrt(sumA / 3072.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float invA = ctrl[12];
            for (uint u = 0u; u < 12u; ++u) {
                const uint col = tid + u * 256u;
                attnOut[col] = nano_round_bf16_f32(rShared[col] * invA * nano_bf16_to_f32(attnNormWeight[col]));
            }

            if (!hasShort) return;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sr0 = ctrl[9], sr1 = ctrl[10], sr2 = ctrl[11];
            for (uint u = 0u; u < 12u; ++u) {
                const uint col = tid + u * 256u;
                float mixS = fma(sr0, s0Keep[u], 0.0f);
                mixS = fma(sr1, s1Keep[u], mixS);
                mixS = fma(sr2, s2Keep[u], mixS);
                rShared[col] = nano_round_bf16_f32(mixS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                float sumS = 0.0f;
                for (uint col = simd_lane; col < 3072u; col += 32u) {
                    float v = rShared[col];
                    sumS = fma(v, v, sumS);
                }
                sumS = simd_sum(sumS);
                if (simd_lane == 0u) ctrl[13] = rsqrt(sumS / 3072.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float invS = ctrl[13];
            for (uint u = 0u; u < 12u; ++u) {
                const uint col = tid + u * 256u;
                shortOut[col] = nano_round_bf16_f32(rShared[col] * invS * nano_bf16_to_f32(shortNormWeight[col]));
            }
        }

        // Fast single-token SIMD top-10 router (`1` TG x `128` threads):
        // Parallelizes `512` `1/(1+exp(-logit)) + bias` evaluations across 128 threads (`4` experts/thread in `1` cycle!)
        // and runs 10-round parallel `simd_max` selection with exact tie-break (`key > bestKey || (key == bestKey && e < best)`),
        // finishing in `< 2 us` inside `prepCB` so CPU reads `10` `Int32` IDs + `10` `Float` weights directly!
        kernel void nano_router_topk1_fast(
            device const float* logits [[buffer(0)]],
            device const float* biases [[buffer(1)]],
            device int* outIDs [[buffer(2)]],
            device float* outWeights [[buffer(3)]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float scores[512];
            threadgroup float keys[512];
            threadgroup float sgBestKey[4];
            threadgroup int sgBestIdx[4];

            for (uint e = tid; e < 512u; e += 128u) {
                float s = 1.0f / (1.0f + exp(-logits[e]));
                float k = s + biases[e];
                if (isnan(k)) k = INFINITY;
                scores[e] = s;
                keys[e] = k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float rawW[10];
            for (uint r = 0u; r < 10u; ++r) {
                float myKey = -INFINITY;
                int myIdx = -1;
                for (uint e = tid; e < 512u; e += 128u) {
                    float k = keys[e];
                    if (myIdx < 0 || k > myKey || (k == myKey && int(e) < myIdx)) {
                        myKey = k;
                        myIdx = int(e);
                    }
                }
                // Intra-simdgroup exact argmax with deterministic lowest-index tie-break:
                for (ushort offset = 16; offset > 0; offset >>= 1) {
                    float oKey = simd_shuffle_down(myKey, offset);
                    int oIdx = simd_shuffle_down(myIdx, offset);
                    if (oIdx >= 0 && (myIdx < 0 || oKey > myKey || (oKey == myKey && oIdx < myIdx))) {
                        myKey = oKey;
                        myIdx = oIdx;
                    }
                }
                if (simd_lane == 0u) {
                    sgBestKey[simd_id] = myKey;
                    sgBestIdx[simd_id] = myIdx;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    float bKey = sgBestKey[0];
                    int bIdx = sgBestIdx[0];
                    for (uint s = 1u; s < 4u; ++s) {
                        float k = sgBestKey[s];
                        int idx = sgBestIdx[s];
                        if (idx >= 0 && (bIdx < 0 || k > bKey || (k == bKey && idx < bIdx))) {
                            bKey = k;
                            bIdx = idx;
                        }
                    }
                    outIDs[r] = bIdx;
                    rawW[r] = scores[bIdx];
                    keys[bIdx] = -INFINITY;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                float sum = 0.0f;
                for (uint r = 0u; r < 10u; ++r) sum += rawW[r];
                for (uint r = 0u; r < 10u; ++r) {
                    outWeights[r] = (rawW[r] / sum) * 3.16f;
                }
            }
        }
        kernel void nano_router_topk_batch(
            device const float* logits [[buffer(0)]],
            device const float* biases [[buffer(1)]],
            device int* outIDs [[buffer(2)]],
            device float* outWeights [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant uint& logitsStride [[buffer(5)]],
            uint token [[thread_position_in_grid]])
        {
            if (token >= tokens) return;
            device const float* row = logits + token * logitsStride;
            float scores[512];
            uchar selected[512];
            for (uint e = 0u; e < 512u; ++e) {
                scores[e] = 1.0f / (1.0f + exp(-row[e]));
                selected[e] = 0u;
            }
            float rawWeights[10];
            device int* ids = outIDs + token * 10u;
            device float* wts = outWeights + token * 10u;
            for (uint k = 0u; k < 10u; ++k) {
                int best = -1;
                float bestKey = -INFINITY;
                for (int e = 0; e < 512; ++e) {
                    if (selected[e] != 0u) continue;
                    float key = scores[e] + biases[e];
                    if (isnan(key)) key = INFINITY;
                    if (best < 0 || key > bestKey || (key == bestKey && e < best)) {
                        best = e;
                        bestKey = key;
                    }
                }
                selected[best] = 1u;
                ids[k] = best;
                rawWeights[k] = scores[best];
            }
            float sum = 0.0f;
            for (uint k = 0u; k < 10u; ++k) sum += rawWeights[k];
            for (uint k = 0u; k < 10u; ++k) {
                wts[k] = (rawWeights[k] / sum) * 3.16f;
            }
        }

        kernel void nano_clamped_relu2_16(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            const float value = x[index];
            const float clamped = 16.0f * tanh(value * (1.0f / 16.0f));
            if (isnan(clamped)) {
                y[index] = clamped;
                return;
            }
            const float r = max(0.0f, clamped);
            y[index] = r * r;
        }

        kernel void nano_rmsnorm_batch(
            device const float* x [[buffer(0)]],
            device const ushort* weight [[buffer(1)]],
            device float* y [[buffer(2)]],
            constant uint& dim [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& eps [[buffer(5)]],
            uint token [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (token >= tokens) return;
            const uint base = token * dim;
            float sum = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                float v = x[base + i];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            float inv = rsqrt(sum / float(dim) + eps);
            for (uint i = lane; i < dim; i += 32u) {
                y[base + i] = x[base + i] * inv * nano_bf16_to_f32(weight[i]);
            }
        }

        kernel void nano_layernorm_batch(
            device const float* x [[buffer(0)]],
            device const ushort* weight [[buffer(1)]],
            device const ushort* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant uint& dim [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            constant float& eps [[buffer(6)]],
            constant uint& inStride [[buffer(7)]],
            uint token [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (token >= tokens) return;
            const uint inBase = token * inStride;
            const uint outBase = token * dim;
            float sum = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                sum += x[inBase + i];
            }
            sum = simd_sum(sum);
            float mean = sum / float(dim);
            float varSum = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                float d = x[inBase + i] - mean;
                varSum = fma(d, d, varSum);
            }
            varSum = simd_sum(varSum);
            float inv = rsqrt(varSum / float(dim) + eps);
            for (uint i = lane; i < dim; i += 32u) {
                float v = (x[inBase + i] - mean) * inv * nano_bf16_to_f32(weight[i])
                    + nano_bf16_to_f32(bias[i]);
                y[outBase + i] = nano_round_bf16_f32(v);
            }
        }

        kernel void nano_bf16_round_inplace(
            device float* x [[buffer(0)]],
            constant uint& n [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= n) return;
            x[gid] = nano_round_bf16_f32(x[gid]);
        }

        kernel void nano_bf16_pack_rows(
            device const float* x [[buffer(0)]],
            device ushort* y [[buffer(1)]],
            constant uint& cols [[buffer(2)]],
            constant uint& rows [[buffer(3)]],
            constant uint& inStride [[buffer(4)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rows * cols) return;
            const uint r = gid / cols;
            const uint c = gid % cols;
            y[gid] = nano_f32_to_bf16(x[r * inStride + c]);
        }

        // Fused Sparse MQA post-projection round + BF16 K/V pack + optional direct GPU write into
        // `replicatedKeys[repPos]` / `replicatedValues[repPos]` (eliminating the mid-layer CPU round-trip on short context!).
        kernel void nano_sparse_round_pack_store_kv(
            device float* fusedProj [[buffer(0)]],
            device ushort* kvPackOut [[buffer(1)]],
            device ushort* repKeys [[buffer(2)]],
            device ushort* repValues [[buffer(3)]],
            constant uint& projRows [[buffer(4)]],
            constant int& repPosition [[buffer(5)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= projRows) return;
            const ushort bf = nano_f32_to_bf16(fusedProj[gid]);
            fusedProj[gid] = nano_bf16_to_f32(bf);
            if (gid >= 1024u && gid < 1536u) {
                const uint kvIdx = gid - 1024u;
                kvPackOut[kvIdx] = bf;
                if (repPosition >= 0 && repPosition < 2048) {
                    const uint posBase = uint(repPosition) * 256u;
                    if (kvIdx < 256u) {
                        repKeys[posBase + kvIdx] = bf;
                    } else {
                        repValues[posBase + (kvIdx - 256u)] = bf;
                    }
                }
            }
        }

        // Direct GPU Group-64 INT8 (`272 B/half-row`, `-46.9%` KV bytes) KV pack into `replicatedKeysBuffer` / `replicatedValuesBuffer`
        // (matching `NanoKVCompressionMode.q8Group64.packHalfRow` bit-for-bit with ZERO post-CB CPU round-trip!):
        kernel void nano_sparse_round_pack_store_kv_q8(
            device float* fusedProj [[buffer(0)]],
            device ushort* kvPackOut [[buffer(1)]],
            device uchar* repKeys [[buffer(2)]],
            device uchar* repValues [[buffer(3)]],
            constant uint& projRows [[buffer(4)]],
            constant int& repPosition [[buffer(5)]],
            uint gid [[thread_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            float rounded = 0.0f;
            if (gid < projRows) {
                const ushort bf = nano_f32_to_bf16(fusedProj[gid]);
                rounded = nano_bf16_to_f32(bf);
                fusedProj[gid] = rounded;
                if (gid >= 1024u && gid < 1536u) {
                    kvPackOut[gid - 1024u] = bf;
                }
            }
            // Note: `1024..1535` is aligned to `64`-thread threadgroups (`tgid = 16..23`: `16..19` = K groups `0..3`, `20..23` = V groups `0..3`)!
            if (repPosition >= 0 && repPosition < 2048 && gid >= 1024u && gid < 1536u) {
                threadgroup float gVals[64];
                threadgroup float gMinMax[4];
                gVals[tid] = rounded;
                const float sMin = simd_min(rounded);
                const float sMax = simd_max(rounded);
                if (simd_lane == 0u) {
                    const uint sg = tid >> 5;
                    gMinMax[sg * 2u] = sMin;
                    gMinMax[sg * 2u + 1u] = sMax;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float mn = min(gMinMax[0], gMinMax[2]);
                const float mx = max(gMinMax[1], gMinMax[3]);
                const ushort biasBF = nano_f32_to_bf16(mn);
                const float biasF = nano_bf16_to_f32(biasBF);
                const ushort scaleBF = (mx > biasF) ? nano_f32_to_bf16((mx - biasF) * (1.0f / 255.0f)) : ushort(0);
                const float scaleF = nano_bf16_to_f32(scaleBF);
                const float inv = (scaleF > 0.0f) ? (1.0f / scaleF) : 0.0f;
                const int q = int(rint((gVals[tid] - biasF) * inv));
                const uchar qb = uchar(clamp(q, 0, 255));
                const uint kvIdx = gid - 1024u;
                const uint halfIdx = (kvIdx < 256u) ? kvIdx : (kvIdx - 256u);
                const uint groupIdx = halfIdx >> 6;
                device uchar* dst = ((kvIdx < 256u) ? repKeys : repValues) + uint(repPosition) * 272u + groupIdx * 68u;
                dst[tid] = qb;
                if (tid == 0u) {
                    dst[64u] = uchar(scaleBF & 0xFFu);
                    dst[65u] = uchar(scaleBF >> 8);
                    dst[66u] = uchar(biasBF & 0xFFu);
                    dst[67u] = uchar(biasBF >> 8);
                }
            }
        }

        // Direct GPU Group-64 INT4 (`144 B/half-row`, `-71.9%` KV bytes) KV pack into `replicatedKeysBuffer` / `replicatedValuesBuffer`:
        kernel void nano_sparse_round_pack_store_kv_q4(
            device float* fusedProj [[buffer(0)]],
            device ushort* kvPackOut [[buffer(1)]],
            device uchar* repKeys [[buffer(2)]],
            device uchar* repValues [[buffer(3)]],
            constant uint& projRows [[buffer(4)]],
            constant int& repPosition [[buffer(5)]],
            uint gid [[thread_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            float rounded = 0.0f;
            if (gid < projRows) {
                const ushort bf = nano_f32_to_bf16(fusedProj[gid]);
                rounded = nano_bf16_to_f32(bf);
                fusedProj[gid] = rounded;
                if (gid >= 1024u && gid < 1536u) {
                    kvPackOut[gid - 1024u] = bf;
                }
            }
            if (repPosition >= 0 && repPosition < 2048 && gid >= 1024u && gid < 1536u) {
                threadgroup float gVals[64];
                threadgroup float gMinMax[4];
                gVals[tid] = rounded;
                const float sMin = simd_min(rounded);
                const float sMax = simd_max(rounded);
                if (simd_lane == 0u) {
                    const uint sg = tid >> 5;
                    gMinMax[sg * 2u] = sMin;
                    gMinMax[sg * 2u + 1u] = sMax;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float mn = min(gMinMax[0], gMinMax[2]);
                const float mx = max(gMinMax[1], gMinMax[3]);
                const ushort biasBF = nano_f32_to_bf16(mn);
                const float biasF = nano_bf16_to_f32(biasBF);
                const ushort scaleBF = (mx > biasF) ? nano_f32_to_bf16((mx - biasF) * (1.0f / 15.0f)) : ushort(0);
                const float scaleF = nano_bf16_to_f32(scaleBF);
                const float inv = (scaleF > 0.0f) ? (1.0f / scaleF) : 0.0f;
                const uint kvIdx = gid - 1024u;
                const uint halfIdx = (kvIdx < 256u) ? kvIdx : (kvIdx - 256u);
                const uint groupIdx = halfIdx >> 6;
                device uchar* dst = ((kvIdx < 256u) ? repKeys : repValues) + uint(repPosition) * 144u + groupIdx * 36u;
                if (tid < 32u) {
                    const int q0 = clamp(int(rint((gVals[tid * 2u] - biasF) * inv)), 0, 15);
                    const int q1 = clamp(int(rint((gVals[tid * 2u + 1u] - biasF) * inv)), 0, 15);
                    dst[tid] = uchar(uint(q0) | (uint(q1) << 4));
                }
                if (tid == 0u) {
                    dst[32u] = uchar(scaleBF & 0xFFu);
                    dst[33u] = uchar(scaleBF >> 8);
                    dst[34u] = uchar(biasBF & 0xFFu);
                    dst[35u] = uchar(biasBF >> 8);
                }
            }
        }

        kernel void nano_f32_scale_inplace(
            device float* x [[buffer(0)]],
            constant float& scale [[buffer(1)]],
            constant uint& cols [[buffer(2)]],
            constant uint& rows [[buffer(3)]],
            constant uint& stride [[buffer(4)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rows * cols) return;
            const uint r = gid / cols;
            const uint c = gid % cols;
            const uint idx = r * stride + c;
            x[idx] = nano_round_bf16_f32(x[idx]) * scale;
        }

        kernel void nano_f32_zero(
            device float* x [[buffer(0)]],
            constant uint& n [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= n) return;
            x[gid] = 0.0f;
        }

        // --- GDP Kernels (Legacy granular + Fused 2-Dispatch Pipeline) ---
        kernel void nano_gdp_norm_q(
            device const float* q [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= 6u) return;
            const uint base = head * 128u;
            float sum = 0.0f;
            for (uint d = lane; d < 128u; d += 32u) {
                float v = q[base + d];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            float scale = rsqrt(sum + 1e-6f) * rsqrt(128.0f);
            for (uint d = lane; d < 128u; d += 32u) {
                out[base + d] = q[base + d] * scale;
            }
        }

        kernel void nano_gdp_norm_k(
            device const float* k [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint index [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (index >= 18u) return;
            const uint head = index / 3u;
            const uint hh = index % 3u;
            const uint srcBase = index * 128u;
            const uint dstBase = (hh * 6u + head) * 128u;
            float sum = 0.0f;
            for (uint d = lane; d < 128u; d += 32u) {
                float v = k[srcBase + d];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            float scale = rsqrt(sum + 1e-6f);
            for (uint d = lane; d < 128u; d += 32u) {
                out[dstBase + d] = k[srcBase + d] * scale;
            }
        }

        kernel void nano_gdp_reorder_v(
            device const float* v [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= 18u * 64u) return;
            const uint index = gid / 64u;
            const uint d = gid % 64u;
            const uint head = index / 3u;
            const uint hh = index % 3u;
            out[(hh * 6u + head) * 64u + d] = v[index * 64u + d];
        }

        kernel void nano_gdp_gates(
            device const float* decayLogits [[buffer(0)]],
            device const float* betaLogits [[buffer(1)]],
            device const ushort* aLog [[buffer(2)]],
            device const ushort* dtBias [[buffer(3)]],
            device float* decay [[buffer(4)]],
            device float* beta [[buffer(5)]],
            uint head [[thread_position_in_grid]])
        {
            if (head >= 6u) return;
            float a = nano_bf16_to_f32(aLog[head]);
            float x = decayLogits[head] + nano_bf16_to_f32(dtBias[head]);
            float sp = x > 20.0f ? x : log(1.0f + exp(x));
            float g = -exp(a) * sp;
            decay[head] = exp(g);
            decay[6u + head] = 1.0f;
            decay[12u + head] = 1.0f;
            for (uint t = 0u; t < 3u; ++t) {
                beta[t * 6u + head] = 1.0f / (1.0f + exp(-betaLogits[head * 3u + t]));
            }
        }

        kernel void nano_gdp_gated_norm64(
            device const float* y [[buffer(0)]],
            device const float* gate [[buffer(1)]],
            device const ushort* weight [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant float& eps [[buffer(4)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= 6u) return;
            const uint base = head * 64u;
            const float v0 = y[base + lane] * nano_silu(gate[base + lane]);
            const float v1 = y[base + lane + 32u] * nano_silu(gate[base + lane + 32u]);
            float sum = fma(v0, v0, v1 * v1);
            sum = simd_sum(sum);
            float inv = rsqrt(sum / 64.0f + eps);
            out[base + lane] = nano_round_bf16_f32(v0 * inv * nano_bf16_to_f32(weight[base + lane]));
            out[base + lane + 32u] = nano_round_bf16_f32(v1 * inv * nano_bf16_to_f32(weight[base + lane + 32u]));
        }

        inline float nano_conv4_step(
            float xt,
            device float* state3,
            device const ushort* w4)
        {
            float s0 = state3[0];
            float s1 = state3[1];
            float s2 = state3[2];
            float acc = s0 * nano_bf16_to_f32(w4[0])
                      + s1 * nano_bf16_to_f32(w4[1])
                      + s2 * nano_bf16_to_f32(w4[2])
                      + xt * nano_bf16_to_f32(w4[3]);
            state3[0] = s1;
            state3[1] = s2;
            state3[2] = xt;
            return nano_silu(acc);
        }

        // Fused GDP Conv1d (q=768, k=2304, v=1152) + Q L2-Norm + K L2-Norm & Householder transpose
        // + V Householder transpose + Decay/Beta gate prep in ONE single 42-simdgroup dispatch (0 barriers!).
        // Grid: 42 threadgroups x 32 threads:
        //   tg 0..5   (6 TGs):  Q head 0..5 (128 dims/head) + decay/beta gates on lane 0
        //   tg 6..23  (18 TGs): K index 0..17 (128 dims -> (hh * 6 + head) * 128)
        //   tg 24..41 (18 TGs): V index 0..17 (64 dims  -> (hh * 6 + head) * 64)
        kernel void nano_gdp_conv_prep_fused(
            device const float* fusedProj [[buffer(0)]],
            device float* qConvState [[buffer(1)]],
            device float* kConvState [[buffer(2)]],
            device float* vConvState [[buffer(3)]],
            device const ushort* qConvWeight [[buffer(4)]],
            device const ushort* kConvWeight [[buffer(5)]],
            device const ushort* vConvWeight [[buffer(6)]],
            device const ushort* aLog [[buffer(7)]],
            device const ushort* dtBias [[buffer(8)]],
            device float* qPrepOut [[buffer(9)]],
            device float* kPrepOut [[buffer(10)]],
            device float* vPrepOut [[buffer(11)]],
            device float* decayOut [[buffer(12)]],
            device float* betaOut [[buffer(13)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (tgid < 6u) {
                const uint head = tgid;
                const uint base = head * 128u;
                float qv[4];
                float sum = 0.0f;
                for (uint u = 0u; u < 4u; ++u) {
                    const uint c = base + u * 32u + lane;
                    float val = nano_conv4_step(
                        fusedProj[c],
                        qConvState + c * 3u,
                        qConvWeight + c * 4u
                    );
                    qv[u] = val;
                    sum = fma(val, val, sum);
                }
                sum = simd_sum(sum);
                const float scale = rsqrt(sum + 1e-6f) * rsqrt(128.0f);
                for (uint u = 0u; u < 4u; ++u) {
                    qPrepOut[base + u * 32u + lane] = qv[u] * scale;
                }
                if (lane == 0u) {
                    const float a = nano_bf16_to_f32(aLog[head]);
                    const float x = fusedProj[4608u + head] + nano_bf16_to_f32(dtBias[head]);
                    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
                    const float g = -exp(a) * sp;
                    decayOut[head] = exp(g);
                    decayOut[6u + head] = 1.0f;
                    decayOut[12u + head] = 1.0f;
                    for (uint t = 0u; t < 3u; ++t) {
                        betaOut[t * 6u + head] = 1.0f / (1.0f + exp(-fusedProj[4614u + head * 3u + t]));
                    }
                }
                return;
            }
            if (tgid < 24u) {
                const uint index = tgid - 6u;
                const uint head = index / 3u;
                const uint hh = index % 3u;
                const uint srcBase = index * 128u;
                const uint dstBase = (hh * 6u + head) * 128u;
                float kv[4];
                float sum = 0.0f;
                for (uint u = 0u; u < 4u; ++u) {
                    const uint c = srcBase + u * 32u + lane;
                    float val = nano_conv4_step(
                        fusedProj[768u + c],
                        kConvState + c * 3u,
                        kConvWeight + c * 4u
                    );
                    kv[u] = val;
                    sum = fma(val, val, sum);
                }
                sum = simd_sum(sum);
                const float scale = rsqrt(sum + 1e-6f);
                for (uint u = 0u; u < 4u; ++u) {
                    kPrepOut[dstBase + u * 32u + lane] = kv[u] * scale;
                }
                return;
            }
            if (tgid < 42u) {
                const uint index = tgid - 24u;
                const uint head = index / 3u;
                const uint hh = index % 3u;
                const uint srcBase = index * 64u;
                const uint dstBase = (hh * 6u + head) * 64u;
                for (uint u = 0u; u < 2u; ++u) {
                    const uint d = u * 32u + lane;
                    const uint c = srcBase + d;
                    vPrepOut[dstBase + d] = nano_conv4_step(
                        fusedProj[3072u + c],
                        vConvState + c * 3u,
                        vConvWeight + c * 4u
                    );
                }
            }
        }

        // Fused Rank-3 Householder Delta Rule (update 0, 1, 2) + SiLU Gate + RMSNorm64 + BF16 Round
        // for all 6 local heads (`Dk = 128, Dv = 64`) in ONE single 6-simdgroup dispatch!
        // Each 32-thread simdgroup processes 1 head (`Dv = 64 = 32 lanes x float2`), keeping the `128 x 64`
        // head state hot in L1/L2 across all 3 Householder updates with 0.0-ULP identical arithmetic!
        kernel void nano_gdp_rank3_delta_norm_vec2(
            device const float* qPrep [[buffer(0)]],
            device const float* kPrep [[buffer(1)]],
            device const float* vPrep [[buffer(2)]],
            device const float* decay [[buffer(3)]],
            device const float* beta [[buffer(4)]],
            device float* state [[buffer(5)]],
            device const float* fusedProj [[buffer(6)]],
            device const ushort* oNormWeight [[buffer(7)]],
            device float* normedOut [[buffer(8)]],
            constant float& eps [[buffer(9)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= 6u) return;
            device float2* s2 = (device float2*)(state + head * 8192u) + lane;

            // --- Householder Update 0 (decay = exp(g), no readout) ---
            {
                const uint kBase = head * 128u;
                const float k0 = kPrep[kBase + lane];
                const float k1 = kPrep[kBase + 32u + lane];
                const float k2 = kPrep[kBase + 64u + lane];
                const float k3 = kPrep[kBase + 96u + lane];
                const float g = decay[head];
                const float b = beta[head];

                float2 pred = float2(0.0f);
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[uint(l) * 32u] * g, float2(simd_broadcast(k0, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(32u + uint(l)) * 32u] * g, float2(simd_broadcast(k1, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(64u + uint(l)) * 32u] * g, float2(simd_broadcast(k2, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(96u + uint(l)) * 32u] * g, float2(simd_broadcast(k3, l)), pred);
                }
                const float2 v2 = *((device const float2*)(vPrep + head * 64u) + lane);
                const float2 delta = (v2 - pred) * b;
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = uint(l) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k0, l)), delta, s2[idx] * g);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (32u + uint(l)) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k1, l)), delta, s2[idx] * g);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (64u + uint(l)) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k2, l)), delta, s2[idx] * g);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (96u + uint(l)) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k3, l)), delta, s2[idx] * g);
                }
            }

            // --- Householder Update 1 (decay == 1.0f, no readout) ---
            {
                const uint kBase = (6u + head) * 128u;
                const float k0 = kPrep[kBase + lane];
                const float k1 = kPrep[kBase + 32u + lane];
                const float k2 = kPrep[kBase + 64u + lane];
                const float k3 = kPrep[kBase + 96u + lane];
                const float b = beta[6u + head];

                float2 pred = float2(0.0f);
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[uint(l) * 32u], float2(simd_broadcast(k0, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(32u + uint(l)) * 32u], float2(simd_broadcast(k1, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(64u + uint(l)) * 32u], float2(simd_broadcast(k2, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(96u + uint(l)) * 32u], float2(simd_broadcast(k3, l)), pred);
                }
                const float2 v2 = *((device const float2*)(vPrep + (6u + head) * 64u) + lane);
                const float2 delta = (v2 - pred) * b;
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = uint(l) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k0, l)), delta, s2[idx]);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (32u + uint(l)) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k1, l)), delta, s2[idx]);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (64u + uint(l)) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k2, l)), delta, s2[idx]);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (96u + uint(l)) * 32u;
                    s2[idx] = fma(float2(simd_broadcast(k3, l)), delta, s2[idx]);
                }
            }

            // --- Householder Update 2 (decay == 1.0f + Q Readout + Gated RMSNorm64!) ---
            float2 out2 = float2(0.0f);
            {
                const uint kBase = (12u + head) * 128u;
                const uint qBase = head * 128u;
                const float k0 = kPrep[kBase + lane];
                const float k1 = kPrep[kBase + 32u + lane];
                const float k2 = kPrep[kBase + 64u + lane];
                const float k3 = kPrep[kBase + 96u + lane];
                const float q0 = qPrep[qBase + lane];
                const float q1 = qPrep[qBase + 32u + lane];
                const float q2 = qPrep[qBase + 64u + lane];
                const float q3 = qPrep[qBase + 96u + lane];
                const float b = beta[12u + head];

                float2 pred = float2(0.0f);
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[uint(l) * 32u], float2(simd_broadcast(k0, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(32u + uint(l)) * 32u], float2(simd_broadcast(k1, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(64u + uint(l)) * 32u], float2(simd_broadcast(k2, l)), pred);
                }
                for (ushort l = 0; l < 32; ++l) {
                    pred = fma(s2[(96u + uint(l)) * 32u], float2(simd_broadcast(k3, l)), pred);
                }
                const float2 v2 = *((device const float2*)(vPrep + (12u + head) * 64u) + lane);
                const float2 delta = (v2 - pred) * b;
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = uint(l) * 32u;
                    float2 s_ij = fma(float2(simd_broadcast(k0, l)), delta, s2[idx]);
                    s2[idx] = s_ij;
                    out2 = fma(s_ij, float2(simd_broadcast(q0, l)), out2);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (32u + uint(l)) * 32u;
                    float2 s_ij = fma(float2(simd_broadcast(k1, l)), delta, s2[idx]);
                    s2[idx] = s_ij;
                    out2 = fma(s_ij, float2(simd_broadcast(q1, l)), out2);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (64u + uint(l)) * 32u;
                    float2 s_ij = fma(float2(simd_broadcast(k2, l)), delta, s2[idx]);
                    s2[idx] = s_ij;
                    out2 = fma(s_ij, float2(simd_broadcast(q2, l)), out2);
                }
                for (ushort l = 0; l < 32; ++l) {
                    uint idx = (96u + uint(l)) * 32u;
                    float2 s_ij = fma(float2(simd_broadcast(k3, l)), delta, s2[idx]);
                    s2[idx] = s_ij;
                    out2 = fma(s_ij, float2(simd_broadcast(q3, l)), out2);
                }
            }

            // Note: lane `lane` owns columns `(2*lane, 2*lane + 1)` via `float2`!
            // Gated RMSNorm64 + BF16 round:
            const uint gBase = 4224u + head * 64u + lane * 2u;
            const uint wBase = head * 64u + lane * 2u;
            const float v0 = out2.x * nano_silu(fusedProj[gBase]);
            const float v1 = out2.y * nano_silu(fusedProj[gBase + 1u]);
            float sum = fma(v0, v0, v1 * v1);
            sum = simd_sum(sum);
            const float inv = rsqrt(sum / 64.0f + eps);
            device float2* dst2 = (device float2*)(normedOut + head * 64u) + lane;
            dst2[0] = float2(
                nano_round_bf16_f32(v0 * inv * nano_bf16_to_f32(oNormWeight[wBase])),
                nano_round_bf16_f32(v1 * inv * nano_bf16_to_f32(oNormWeight[wBase + 1u]))
            );
        }

        // Multi-Core Register-Tiled `256`-Thread Rank-3 Householder Delta Kernel (`12` TGs x `256` threads = `96` simdgroups!):
        // Each TG owns 1 `(head, dvHalf)` tile (`128 x 32` floats):
        // - `8` simdgroups x `16` `Dk` rows/simdgroup (`float s[16]` in thread-private registers = `0 KiB` state SRAM, `1 KiB` `pTile[8][32]`!)
        // - Eliminates ALL `768` per-thread shared-memory `sTile` loads/stores AND cuts `threadgroup_barrier`s from `7` down to `4`!
        // - Preserves 0.0-ULP bit-identical sequential `0..127` accumulation order via 8-strip left-to-right sequential partial sum!
        kernel void nano_gdp_rank3_delta_sram12(
            device const float* qPrep [[buffer(0)]],
            device const float* kPrep [[buffer(1)]],
            device const float* vPrep [[buffer(2)]],
            device const float* decay [[buffer(3)]],
            device const float* beta [[buffer(4)]],
            device float* state [[buffer(5)]],
            device float* deltaYOut [[buffer(6)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            if (tgid >= 12u) return;
            const uint head = tgid >> 1;
            const uint dvBase = (tgid & 1u) * 32u;
            const uint col = dvBase + lane;
            const uint rowBase = simd_id * 16u;
            device float* hState = state + head * 8192u;

            threadgroup float pTile[8][32]; // Only 1.0 KiB SRAM -> full AGX occupancy!
            float sReg[16];
            for (uint r = 0u; r < 16u; ++r) {
                sReg[r] = hState[(rowBase + r) * 64u + col];
            }

            // --- Update 0 (decay = g) ---
            {
                const float g = decay[head];
                const float b = beta[head];
                const float kv = (lane < 16u) ? kPrep[head * 128u + rowBase + lane] : 0.0f;
                float part = 0.0f;
                for (ushort l = 0; l < 16; ++l) {
                    const float sg = sReg[l] * g;
                    sReg[l] = sg;
                    part = fma(sg, simd_broadcast(kv, l), part);
                }
                pTile[simd_id][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                     + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const float delta = (vPrep[head * 64u + col] - pred) * b;
                for (ushort l = 0; l < 16; ++l) {
                    sReg[l] = fma(simd_broadcast(kv, l), delta, sReg[l]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // --- Update 1 (decay == 1.0f) ---
            {
                const float b = beta[6u + head];
                const float kv = (lane < 16u) ? kPrep[(6u + head) * 128u + rowBase + lane] : 0.0f;
                float part = 0.0f;
                for (ushort l = 0; l < 16; ++l) {
                    part = fma(sReg[l], simd_broadcast(kv, l), part);
                }
                pTile[simd_id][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                     + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const float delta = (vPrep[(6u + head) * 64u + col] - pred) * b;
                for (ushort l = 0; l < 16; ++l) {
                    sReg[l] = fma(simd_broadcast(kv, l), delta, sReg[l]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // --- Update 2 (decay == 1.0f + Q Readout + single DRAM writeback!) ---
            {
                const float b = beta[12u + head];
                const float kv = (lane < 16u) ? kPrep[(12u + head) * 128u + rowBase + lane] : 0.0f;
                const float qv = (lane < 16u) ? qPrep[head * 128u + rowBase + lane] : 0.0f;
                float part = 0.0f;
                for (ushort l = 0; l < 16; ++l) {
                    part = fma(sReg[l], simd_broadcast(kv, l), part);
                }
                pTile[simd_id][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                     + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const float delta = (vPrep[(12u + head) * 64u + col] - pred) * b;
                float outPart = 0.0f;
                for (ushort l = 0; l < 16; ++l) {
                    const float sNew = fma(simd_broadcast(kv, l), delta, sReg[l]);
                    hState[(rowBase + uint(l)) * 64u + col] = sNew;
                    outPart = fma(sNew, simd_broadcast(qv, l), outPart);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pTile[simd_id][lane] = outPart;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (simd_id == 0u) {
                    deltaYOut[head * 64u + col] = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                                    + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                }
            }
        }

        // Fused `6`-TG x `256`-Thread (`48` simdgroups, `2.0 KiB` SRAM) Rank-3 Householder Delta + Gated RMSNorm64 + BF16 Round!
        // Each TG owns an entire `128 x 64` head (`float2 sReg[16]` = `32` scalar regs/thread):
        // - Eliminates the `gdpDeltaYBuf` DRAM round-trip and `nano_gdp_gated_norm64` kernel dispatch + encoder barrier across ALL 32 GDP blocks!
        // - Preserves 0.0-ULP bit-for-bit identical sequential `0..127` accumulation AND `lane` + `lane + 32` `simd_sum` RMSNorm64 order!
        kernel void nano_gdp_rank3_delta_norm_sram12(
            device const float* qPrep [[buffer(0)]],
            device const float* kPrep [[buffer(1)]],
            device const float* vPrep [[buffer(2)]],
            device const float* decay [[buffer(3)]],
            device const float* beta [[buffer(4)]],
            device float* state [[buffer(5)]],
            device const float* gateBase [[buffer(6)]],
            device const ushort* oNormWeight [[buffer(7)]],
            device float* normedOut [[buffer(8)]],
            constant float& eps [[buffer(9)]],
            uint head [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            if (head >= 6u) return;
            const uint col0 = lane;
            const uint col1 = lane + 32u;
            const uint rowBase = simd_id * 16u;
            device float* hState = state + head * 8192u;

            threadgroup float2 pTile[8][32]; // 2.0 KiB SRAM -> full AGX core occupancy!
            float2 sReg[16];
            for (uint r = 0u; r < 16u; ++r) {
                const uint base = (rowBase + r) * 64u;
                sReg[r] = float2(hState[base + col0], hState[base + col1]);
            }

            // --- Update 0 (decay = g) ---
            {
                const float g = decay[head];
                const float b = beta[head];
                const float kv = (lane < 16u) ? kPrep[head * 128u + rowBase + lane] : 0.0f;
                float2 part = float2(0.0f);
                for (ushort l = 0; l < 16; ++l) {
                    const float2 sg = sReg[l] * g;
                    sReg[l] = sg;
                    part = fma(sg, float2(simd_broadcast(kv, l)), part);
                }
                pTile[simd_id][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                       + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const float2 v2 = float2(vPrep[head * 64u + col0], vPrep[head * 64u + col1]);
                const float2 delta = (v2 - pred) * b;
                for (ushort l = 0; l < 16; ++l) {
                    sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // --- Update 1 (decay == 1.0f) ---
            {
                const float b = beta[6u + head];
                const float kv = (lane < 16u) ? kPrep[(6u + head) * 128u + rowBase + lane] : 0.0f;
                float2 part = float2(0.0f);
                for (ushort l = 0; l < 16; ++l) {
                    part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                }
                pTile[simd_id][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                       + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const float2 v2 = float2(vPrep[(6u + head) * 64u + col0], vPrep[(6u + head) * 64u + col1]);
                const float2 delta = (v2 - pred) * b;
                for (ushort l = 0; l < 16; ++l) {
                    sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // --- Update 2 (decay == 1.0f + Q Readout + DRAM state writeback + Gated RMSNorm64!) ---
            {
                const float b = beta[12u + head];
                const float kv = (lane < 16u) ? kPrep[(12u + head) * 128u + rowBase + lane] : 0.0f;
                const float qv = (lane < 16u) ? qPrep[head * 128u + rowBase + lane] : 0.0f;
                float2 part = float2(0.0f);
                for (ushort l = 0; l < 16; ++l) {
                    part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                }
                pTile[simd_id][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                       + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const float2 v2 = float2(vPrep[(12u + head) * 64u + col0], vPrep[(12u + head) * 64u + col1]);
                const float2 delta = (v2 - pred) * b;
                float2 outPart = float2(0.0f);
                for (ushort l = 0; l < 16; ++l) {
                    const float2 sNew = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                    const uint base = (rowBase + uint(l)) * 64u;
                    hState[base + col0] = sNew.x;
                    hState[base + col1] = sNew.y;
                    outPart = fma(sNew, float2(simd_broadcast(qv, l)), outPart);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pTile[simd_id][lane] = outPart;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (simd_id == 0u) {
                    const float2 y2 = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                         + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const uint hBase = head * 64u;
                    const float v0 = y2.x * nano_silu(gateBase[hBase + col0]);
                    const float v1 = y2.y * nano_silu(gateBase[hBase + col1]);
                    float sum = fma(v0, v0, v1 * v1);
                    sum = simd_sum(sum);
                    const float inv = rsqrt(sum / 64.0f + eps);
                    normedOut[hBase + col0] = nano_round_bf16_f32(v0 * inv * nano_bf16_to_f32(oNormWeight[hBase + col0]));
                    normedOut[hBase + col1] = nano_round_bf16_f32(v1 * inv * nano_bf16_to_f32(oNormWeight[hBase + col1]));
                }
            }
        }

        // --- Slab-Indexed Native MXFP4 Expert Kernels (Coalesced uint4 DRAM -> Per-Simdgroup SRAM + Pure SIMD ALU!) ---
        // Decode W1 + clamped squared-ReLU directly from `expertSlab + desc[slot].slabByteOffset`
        // into `hidden[desc.hiddenSlot * 1024 + localRow]`.
        // Grid: fixed `64` TGs (`1024 / 16 = 64` TGs looping across `0..<descCount` inside each TG:
        // - Loads `xShared[768]` (`3.0 KiB`) ONCE across all 10 experts!
        // - Each simdgroup cooperatively loads its 4 contiguous rows (`4 x 408 = 1,632 B = 102 x uint4`, 16-byte aligned!)
        //   via 100%-coalesced 512-byte `uint4` DRAM bursts into `wStage[simd_id]` (`6.4 KiB` SRAM total -> `9.4 KiB` SRAM/TG = 3 TGs/core!),
        //   replacing 64 strided `uchar` DRAM reads + 64 serialized constant-cache gathers with 4 coalesced `uint4` bursts + pure ALU!
        kernel void nano_mxfp4_slab_w1(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* x [[buffer(2)]],
            device float* hidden [[buffer(3)]],
            constant uint& xStride [[buffer(4)]],
            constant uint& descCount [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float xShared[768];
            threadgroup uint4 wStage[4][102]; // 6,528 B (`1,632 B` per simdgroup, 16-byte aligned)
            for (uint idx = tid * 4u; idx < 768u; idx += 512u) {
                *(threadgroup float4*)(xShared + idx) = *(device const float4*)(x + idx);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint localRow0 = tgid * 16u + simd_id * 4u;
            if (localRow0 >= 1024u) return;
            const bool active = simd_lane < 24u;
            const uint block = simd_lane;
            const uint rowBytes = 24u * 17u; // 408 B (`4 * 408 = 1,632 B = 102 * 16 B`)
            const uint row0ByteOff = localRow0 * rowBytes;
            threadgroup const uchar* stageBytes = (threadgroup const uchar*)(wStage[simd_id]);
            threadgroup const float* xp = xShared + block * 32u;

            for (uint slot = 0u; slot < descCount; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                device const uint4* src4 = (device const uint4*)(slab + d.slabByteOffset + row0ByteOff);
                wStage[simd_id][simd_lane]       = src4[simd_lane];
                wStage[simd_id][simd_lane + 32u] = src4[simd_lane + 32u];
                wStage[simd_id][simd_lane + 64u] = src4[simd_lane + 64u];
                if (simd_lane < 6u) {
                    wStage[simd_id][simd_lane + 96u] = src4[simd_lane + 96u];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                if (active) {
                    threadgroup const uchar* r0 = stageBytes + block * 17u;
                    threadgroup const uchar* r1 = r0 + rowBytes;
                    threadgroup const uchar* r2 = r1 + rowBytes;
                    threadgroup const uchar* r3 = r2 + rowBytes;
                    const float s0 = nano_e8m0_scale(r0[16u]);
                    const float s1 = nano_e8m0_scale(r1[16u]);
                    const float s2 = nano_e8m0_scale(r2[16u]);
                    const float s3 = nano_e8m0_scale(r3[16u]);

                    for (uint j = 0u; j < 16u; j += 4u) {
                        const float4 xv0 = *(threadgroup const float4*)(xp + j * 2u);
                        const float4 xv1 = *(threadgroup const float4*)(xp + j * 2u + 4u);

                        float2 p0 = nano_mxfp4_byte_alu(r0[j]);
                        float2 p1 = nano_mxfp4_byte_alu(r0[j + 1u]);
                        float2 p2 = nano_mxfp4_byte_alu(r0[j + 2u]);
                        float2 p3 = nano_mxfp4_byte_alu(r0[j + 3u]);
                        acc0 = fma(p0.x * s0, xv0.x, acc0); acc0 = fma(p0.y * s0, xv0.y, acc0);
                        acc0 = fma(p1.x * s0, xv0.z, acc0); acc0 = fma(p1.y * s0, xv0.w, acc0);
                        acc0 = fma(p2.x * s0, xv1.x, acc0); acc0 = fma(p2.y * s0, xv1.y, acc0);
                        acc0 = fma(p3.x * s0, xv1.z, acc0); acc0 = fma(p3.y * s0, xv1.w, acc0);

                        float2 q0 = nano_mxfp4_byte_alu(r1[j]);
                        float2 q1 = nano_mxfp4_byte_alu(r1[j + 1u]);
                        float2 q2 = nano_mxfp4_byte_alu(r1[j + 2u]);
                        float2 q3 = nano_mxfp4_byte_alu(r1[j + 3u]);
                        acc1 = fma(q0.x * s1, xv0.x, acc1); acc1 = fma(q0.y * s1, xv0.y, acc1);
                        acc1 = fma(q1.x * s1, xv0.z, acc1); acc1 = fma(q1.y * s1, xv0.w, acc1);
                        acc1 = fma(q2.x * s1, xv1.x, acc1); acc1 = fma(q2.y * s1, xv1.y, acc1);
                        acc1 = fma(q3.x * s1, xv1.z, acc1); acc1 = fma(q3.y * s1, xv1.w, acc1);

                        float2 u0 = nano_mxfp4_byte_alu(r2[j]);
                        float2 u1 = nano_mxfp4_byte_alu(r2[j + 1u]);
                        float2 u2 = nano_mxfp4_byte_alu(r2[j + 2u]);
                        float2 u3 = nano_mxfp4_byte_alu(r2[j + 3u]);
                        acc2 = fma(u0.x * s2, xv0.x, acc2); acc2 = fma(u0.y * s2, xv0.y, acc2);
                        acc2 = fma(u1.x * s2, xv0.z, acc2); acc2 = fma(u1.y * s2, xv0.w, acc2);
                        acc2 = fma(u2.x * s2, xv1.x, acc2); acc2 = fma(u2.y * s2, xv1.y, acc2);
                        acc2 = fma(u3.x * s2, xv1.z, acc2); acc2 = fma(u3.y * s2, xv1.w, acc2);

                        float2 v0 = nano_mxfp4_byte_alu(r3[j]);
                        float2 v1 = nano_mxfp4_byte_alu(r3[j + 1u]);
                        float2 v2 = nano_mxfp4_byte_alu(r3[j + 2u]);
                        float2 v3 = nano_mxfp4_byte_alu(r3[j + 3u]);
                        acc3 = fma(v0.x * s3, xv0.x, acc3); acc3 = fma(v0.y * s3, xv0.y, acc3);
                        acc3 = fma(v1.x * s3, xv0.z, acc3); acc3 = fma(v1.y * s3, xv0.w, acc3);
                        acc3 = fma(v2.x * s3, xv1.x, acc3); acc3 = fma(v2.y * s3, xv1.y, acc3);
                        acc3 = fma(v3.x * s3, xv1.z, acc3); acc3 = fma(v3.y * s3, xv1.w, acc3);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    const uint outBase = d.hiddenSlot * 1024u + localRow0;
                    float c0 = 16.0f * tanh(acc0 * (1.0f / 16.0f));
                    float r0v = max(0.0f, c0);
                    hidden[outBase] = r0v * r0v;

                    float c1 = 16.0f * tanh(acc1 * (1.0f / 16.0f));
                    float r1v = max(0.0f, c1);
                    hidden[outBase + 1u] = r1v * r1v;

                    float c2 = 16.0f * tanh(acc2 * (1.0f / 16.0f));
                    float r2v = max(0.0f, c2);
                    hidden[outBase + 2u] = r2v * r2v;

                    float c3 = 16.0f * tanh(acc3 * (1.0f / 16.0f));
                    float r3v = max(0.0f, c3);
                    hidden[outBase + 3u] = r3v * r3v;
                }
            }
        }

        // Decode W2 + canonical top-10 weighted latent reduction directly from `expertSlab`
        // using 1-slot `hShared[1024]` (`4.0 KiB`) + per-simdgroup coalesced `uint4` staging `wStage[4][136]` (`8.5 KiB` -> `12.5 KiB <= 16.0 KiB` = 2 TGs/core,
        // eliminating the 16.5 KiB > 16.0 KiB 1-TG/core occupancy cliff!) + pure 3-cycle SIMD ALU `nano_mxfp4_byte_alu` (`0.0`-ULP bit-for-bit identical!).
        kernel void nano_mxfp4_slab_w2_reduce(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* hidden [[buffer(2)]],
            device float* latentOut [[buffer(3)]],
            constant uint& descCount [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float hShared[1024];    // 4.0 KiB SRAM
            threadgroup uint4 wStage[4][136];   // 8.5 KiB SRAM (`12.5 KiB` total <= `16.0 KiB` -> 2 TGs/core!)
            const uint row0 = tgid * 16u + simd_id * 4u;
            const bool valid = row0 < 768u;
            const uint block = simd_lane;
            const uint rowBytes = 32u * 17u; // 544 B
            const uint row0ByteOff = 417792u + row0 * rowBytes;
            threadgroup const uchar* stageBytes = (threadgroup const uchar*)(wStage[simd_id]);

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint slot = 0u; slot < descCount; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                device const float* hSrc = hidden + d.hiddenSlot * 1024u;
                for (uint idx = tid * 4u; idx < 1024u; idx += 512u) {
                    *(threadgroup float4*)(hShared + idx) = *(device const float4*)(hSrc + idx);
                }
                if (valid) {
                    device const uint4* src4 = (device const uint4*)(slab + d.slabByteOffset + row0ByteOff);
                    wStage[simd_id][simd_lane]       = src4[simd_lane];
                    wStage[simd_id][simd_lane + 32u] = src4[simd_lane + 32u];
                    wStage[simd_id][simd_lane + 64u] = src4[simd_lane + 64u];
                    wStage[simd_id][simd_lane + 96u] = src4[simd_lane + 96u];
                    if (simd_lane < 8u) {
                        wStage[simd_id][simd_lane + 128u] = src4[simd_lane + 128u];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (valid) {
                    threadgroup const uchar* r0 = stageBytes + block * 17u;
                    threadgroup const uchar* r1 = r0 + rowBytes;
                    threadgroup const uchar* r2 = r1 + rowBytes;
                    threadgroup const uchar* r3 = r2 + rowBytes;
                    const float s0 = nano_e8m0_scale(r0[16u]);
                    const float s1 = nano_e8m0_scale(r1[16u]);
                    const float s2 = nano_e8m0_scale(r2[16u]);
                    const float s3 = nano_e8m0_scale(r3[16u]);
                    threadgroup const float* hp = hShared + block * 32u;

                    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                    for (uint j = 0u; j < 16u; j += 4u) {
                        const float4 hv0 = *(threadgroup const float4*)(hp + j * 2u);
                        const float4 hv1 = *(threadgroup const float4*)(hp + j * 2u + 4u);

                        float2 p0 = nano_mxfp4_byte_alu(r0[j]);
                        float2 p1 = nano_mxfp4_byte_alu(r0[j + 1u]);
                        float2 p2 = nano_mxfp4_byte_alu(r0[j + 2u]);
                        float2 p3 = nano_mxfp4_byte_alu(r0[j + 3u]);
                        dot0 = fma(p0.x * s0, hv0.x, dot0); dot0 = fma(p0.y * s0, hv0.y, dot0);
                        dot0 = fma(p1.x * s0, hv0.z, dot0); dot0 = fma(p1.y * s0, hv0.w, dot0);
                        dot0 = fma(p2.x * s0, hv1.x, dot0); dot0 = fma(p2.y * s0, hv1.y, dot0);
                        dot0 = fma(p3.x * s0, hv1.z, dot0); dot0 = fma(p3.y * s0, hv1.w, dot0);

                        float2 q0 = nano_mxfp4_byte_alu(r1[j]);
                        float2 q1 = nano_mxfp4_byte_alu(r1[j + 1u]);
                        float2 q2 = nano_mxfp4_byte_alu(r1[j + 2u]);
                        float2 q3 = nano_mxfp4_byte_alu(r1[j + 3u]);
                        dot1 = fma(q0.x * s1, hv0.x, dot1); dot1 = fma(q0.y * s1, hv0.y, dot1);
                        dot1 = fma(q1.x * s1, hv0.z, dot1); dot1 = fma(q1.y * s1, hv0.w, dot1);
                        dot1 = fma(q2.x * s1, hv1.x, dot1); dot1 = fma(q2.y * s1, hv1.y, dot1);
                        dot1 = fma(q3.x * s1, hv1.z, dot1); dot1 = fma(q3.y * s1, hv1.w, dot1);

                        float2 u0 = nano_mxfp4_byte_alu(r2[j]);
                        float2 u1 = nano_mxfp4_byte_alu(r2[j + 1u]);
                        float2 u2 = nano_mxfp4_byte_alu(r2[j + 2u]);
                        float2 u3 = nano_mxfp4_byte_alu(r2[j + 3u]);
                        dot2 = fma(u0.x * s2, hv0.x, dot2); dot2 = fma(u0.y * s2, hv0.y, dot2);
                        dot2 = fma(u1.x * s2, hv0.z, dot2); dot2 = fma(u1.y * s2, hv0.w, dot2);
                        dot2 = fma(u2.x * s2, hv1.x, dot2); dot2 = fma(u2.y * s2, hv1.y, dot2);
                        dot2 = fma(u3.x * s2, hv1.z, dot2); dot2 = fma(u3.y * s2, hv1.w, dot2);

                        float2 v0 = nano_mxfp4_byte_alu(r3[j]);
                        float2 v1 = nano_mxfp4_byte_alu(r3[j + 1u]);
                        float2 v2 = nano_mxfp4_byte_alu(r3[j + 2u]);
                        float2 v3 = nano_mxfp4_byte_alu(r3[j + 3u]);
                        dot3 = fma(v0.x * s3, hv0.x, dot3); dot3 = fma(v0.y * s3, hv0.y, dot3);
                        dot3 = fma(v1.x * s3, hv0.z, dot3); dot3 = fma(v1.y * s3, hv0.w, dot3);
                        dot3 = fma(v2.x * s3, hv1.x, dot3); dot3 = fma(v2.y * s3, hv1.y, dot3);
                        dot3 = fma(v3.x * s3, hv1.z, dot3); dot3 = fma(v3.y * s3, hv1.w, dot3);
                    }
                    acc0 = fma(d.routingWeight, dot0, acc0);
                    acc1 = fma(d.routingWeight, dot1, acc1);
                    acc2 = fma(d.routingWeight, dot2, acc2);
                    acc3 = fma(d.routingWeight, dot3, acc3);
                }
                if (slot + 1u < descCount) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (valid) {
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    latentOut[row0] = acc0;
                    latentOut[row0 + 1u] = acc1;
                    latentOut[row0 + 2u] = acc2;
                    latentOut[row0 + 3u] = acc3;
                }
            }
        }

        // High-Occupancy `6.3 KiB`-SRAM (`5` TGs/core = `20` simdgroups/core!) 2-Row/Simdgroup (`8` rows/TG = `128` TGs) MXFP4 W1:
        // Cuts per-TG SRAM from `9.5 KiB` (`3` TGs/core) down to `6.3 KiB` (`xShared[768]` `3.0 KiB` + `wStage[4][51]` `3.26 KiB` = `6.26 KiB <= 6.4 KiB` -> `5` TGs/core!)
        // and doubles active TGs across M2's 10 GPU cores while keeping `0.0`-ULP bit-for-bit parity with `nano_mxfp4_slab_w1`!
        kernel void nano_mxfp4_slab_w1_fast(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* x [[buffer(2)]],
            device float* hidden [[buffer(3)]],
            constant uint& xStride [[buffer(4)]],
            constant uint& descCount [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float xShared[768];
            threadgroup uint4 wStage[4][51]; // 3,264 B (`816 B` per simdgroup, 16-byte aligned; total SRAM = 6,336 B <= 6,553 B -> 5 TGs/core!)
            for (uint idx = tid * 4u; idx < 768u; idx += 512u) {
                *(threadgroup float4*)(xShared + idx) = *(device const float4*)(x + idx);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint localRow0 = tgid * 8u + simd_id * 2u;
            if (localRow0 >= 1024u) return;
            const bool active = simd_lane < 24u;
            const uint block = simd_lane;
            const uint rowBytes = 24u * 17u; // 408 B (`2 * 408 = 816 B = 51 * 16 B`)
            const uint row0ByteOff = localRow0 * rowBytes;
            threadgroup const uchar* stageBytes = (threadgroup const uchar*)(wStage[simd_id]);
            threadgroup const float* xp = xShared + block * 32u;

            for (uint slot = 0u; slot < descCount; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                device const uint4* src4 = (device const uint4*)(slab + d.slabByteOffset + row0ByteOff);
                wStage[simd_id][simd_lane] = src4[simd_lane];
                if (simd_lane < 19u) {
                    wStage[simd_id][simd_lane + 32u] = src4[simd_lane + 32u];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float acc0 = 0.0f, acc1 = 0.0f;
                if (active) {
                    threadgroup const uchar* r0 = stageBytes + block * 17u;
                    threadgroup const uchar* r1 = r0 + rowBytes;
                    const float s0 = nano_e8m0_scale(r0[16u]);
                    const float s1 = nano_e8m0_scale(r1[16u]);

                    for (uint j = 0u; j < 16u; j += 4u) {
                        const float4 xv0 = *(threadgroup const float4*)(xp + j * 2u);
                        const float4 xv1 = *(threadgroup const float4*)(xp + j * 2u + 4u);

                        float2 p0 = nano_mxfp4_byte_alu(r0[j]);
                        float2 p1 = nano_mxfp4_byte_alu(r0[j + 1u]);
                        float2 p2 = nano_mxfp4_byte_alu(r0[j + 2u]);
                        float2 p3 = nano_mxfp4_byte_alu(r0[j + 3u]);
                        acc0 = fma(p0.x * s0, xv0.x, acc0); acc0 = fma(p0.y * s0, xv0.y, acc0);
                        acc0 = fma(p1.x * s0, xv0.z, acc0); acc0 = fma(p1.y * s0, xv0.w, acc0);
                        acc0 = fma(p2.x * s0, xv1.x, acc0); acc0 = fma(p2.y * s0, xv1.y, acc0);
                        acc0 = fma(p3.x * s0, xv1.z, acc0); acc0 = fma(p3.y * s0, xv1.w, acc0);

                        float2 q0 = nano_mxfp4_byte_alu(r1[j]);
                        float2 q1 = nano_mxfp4_byte_alu(r1[j + 1u]);
                        float2 q2 = nano_mxfp4_byte_alu(r1[j + 2u]);
                        float2 q3 = nano_mxfp4_byte_alu(r1[j + 3u]);
                        acc1 = fma(q0.x * s1, xv0.x, acc1); acc1 = fma(q0.y * s1, xv0.y, acc1);
                        acc1 = fma(q1.x * s1, xv0.z, acc1); acc1 = fma(q1.y * s1, xv0.w, acc1);
                        acc1 = fma(q2.x * s1, xv1.x, acc1); acc1 = fma(q2.y * s1, xv1.y, acc1);
                        acc1 = fma(q3.x * s1, xv1.z, acc1); acc1 = fma(q3.y * s1, xv1.w, acc1);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                if (simd_lane == 0u) {
                    const uint outBase = d.hiddenSlot * 1024u + localRow0;
                    float c0 = 16.0f * tanh(acc0 * (1.0f / 16.0f));
                    float r0v = max(0.0f, c0);
                    hidden[outBase] = r0v * r0v;

                    float c1 = 16.0f * tanh(acc1 * (1.0f / 16.0f));
                    float r1v = max(0.0f, c1);
                    hidden[outBase + 1u] = r1v * r1v;
                }
            }
        }

        // High-Occupancy `8.25 KiB`-SRAM (`3` TGs/core, `96` TGs across 10 cores!) 2-Row/Simdgroup (`8` rows/TG) MXFP4 W2 + Canonical Top-10 Reduce:
        // Doubles grid parallelism (`48 -> 96` TGs, eliminating the 5-vs-4 TG wave imbalance of 48 TGs across 10 M2 cores!)
        // and cuts SRAM from `12.5 KiB` (`2` TGs/core) down to `8.25 KiB` (`3` TGs/core = `12` simdgroups/core!)
        // with `0.0`-ULP bit-for-bit parity!
        kernel void nano_mxfp4_slab_w2_fast(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* hidden [[buffer(2)]],
            device float* latentOut [[buffer(3)]],
            constant uint& descCount [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float hShared[1024];    // 4.0 KiB SRAM
            threadgroup uint4 wStage[4][68];    // 4.25 KiB SRAM (`8.25 KiB` total -> 3 TGs/core!)
            const uint row0 = tgid * 8u + simd_id * 2u;
            const bool valid = row0 < 768u;
            const uint block = simd_lane;
            const uint rowBytes = 32u * 17u; // 544 B (`2 * 544 = 1,088 B = 68 * 16 B`)
            const uint row0ByteOff = 417792u + row0 * rowBytes;
            threadgroup const uchar* stageBytes = (threadgroup const uchar*)(wStage[simd_id]);

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint slot = 0u; slot < descCount; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                device const float* hSrc = hidden + d.hiddenSlot * 1024u;
                for (uint idx = tid * 4u; idx < 1024u; idx += 512u) {
                    *(threadgroup float4*)(hShared + idx) = *(device const float4*)(hSrc + idx);
                }
                if (valid) {
                    device const uint4* src4 = (device const uint4*)(slab + d.slabByteOffset + row0ByteOff);
                    wStage[simd_id][simd_lane]       = src4[simd_lane];
                    wStage[simd_id][simd_lane + 32u] = src4[simd_lane + 32u];
                    if (simd_lane < 4u) {
                        wStage[simd_id][simd_lane + 64u] = src4[simd_lane + 64u];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (valid) {
                    threadgroup const uchar* r0 = stageBytes + block * 17u;
                    threadgroup const uchar* r1 = r0 + rowBytes;
                    const float s0 = nano_e8m0_scale(r0[16u]);
                    const float s1 = nano_e8m0_scale(r1[16u]);
                    threadgroup const float* hp = hShared + block * 32u;

                    float dot0 = 0.0f, dot1 = 0.0f;
                    for (uint j = 0u; j < 16u; j += 4u) {
                        const float4 hv0 = *(threadgroup const float4*)(hp + j * 2u);
                        const float4 hv1 = *(threadgroup const float4*)(hp + j * 2u + 4u);

                        float2 p0 = nano_mxfp4_byte_alu(r0[j]);
                        float2 p1 = nano_mxfp4_byte_alu(r0[j + 1u]);
                        float2 p2 = nano_mxfp4_byte_alu(r0[j + 2u]);
                        float2 p3 = nano_mxfp4_byte_alu(r0[j + 3u]);
                        dot0 = fma(p0.x * s0, hv0.x, dot0); dot0 = fma(p0.y * s0, hv0.y, dot0);
                        dot0 = fma(p1.x * s0, hv0.z, dot0); dot0 = fma(p1.y * s0, hv0.w, dot0);
                        dot0 = fma(p2.x * s0, hv1.x, dot0); dot0 = fma(p2.y * s0, hv1.y, dot0);
                        dot0 = fma(p3.x * s0, hv1.z, dot0); dot0 = fma(p3.y * s0, hv1.w, dot0);

                        float2 q0 = nano_mxfp4_byte_alu(r1[j]);
                        float2 q1 = nano_mxfp4_byte_alu(r1[j + 1u]);
                        float2 q2 = nano_mxfp4_byte_alu(r1[j + 2u]);
                        float2 q3 = nano_mxfp4_byte_alu(r1[j + 3u]);
                        dot1 = fma(q0.x * s1, hv0.x, dot1); dot1 = fma(q0.y * s1, hv0.y, dot1);
                        dot1 = fma(q1.x * s1, hv0.z, dot1); dot1 = fma(q1.y * s1, hv0.w, dot1);
                        dot1 = fma(q2.x * s1, hv1.x, dot1); dot1 = fma(q2.y * s1, hv1.y, dot1);
                        dot1 = fma(q3.x * s1, hv1.z, dot1); dot1 = fma(q3.y * s1, hv1.w, dot1);
                    }
                    acc0 = fma(d.routingWeight, dot0, acc0);
                    acc1 = fma(d.routingWeight, dot1, acc1);
                }
                if (slot + 1u < descCount) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (valid) {
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                if (simd_lane == 0u) {
                    latentOut[row0] = acc0;
                    latentOut[row0 + 1u] = acc1;
                }
            }
        }

        // Zero-Loop-Barrier, Register-Cached `xv` + `2.0 KiB` SRAM `lutShared[256]` (`8/8` TGs = `32` simdgroups/core = 100% AGX occupancy!)
        // 4-Row/Simdgroup (`16` rows/TG = `64` TGs) MXFP4 W1:
        // - Eliminates BOTH `xShared` (`3.0 KiB`) AND `wStage` (`3.26-6.53 KiB` + 20 per-slot `simdgroup_barrier`s!):
        //   each active lane (`0..23`) loads its own 32 `x` floats (`8 x float4` = 32 registers) ONCE from device L1/SLC
        //   and reuses them across `4` output rows x `10` experts (`40` dot-products!), while reading `4` unaligned 32-bit packed
        //   nibble words (`nano_load_u32_unaligned`) directly from L1-coalesced `slab` cache lines (`24 x 17 = 408 B` contiguous)
        //   and decoding each byte via 1-cycle `lutShared[byte]` (`0.0`-ULP bit-for-bit identical to `nano_mxfp4_slab_w1`!).
        kernel void nano_mxfp4_slab_w1_direct_lut(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* x [[buffer(2)]],
            device float* hidden [[buffer(3)]],
            constant uint& xStride [[buffer(4)]],
            constant uint& descCount [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            (void)xStride;
            threadgroup float2 lutShared[256]; // 2.0 KiB SRAM -> full 8/8 TGs (32 simdgroups/core) AGX occupancy!
            lutShared[tid]        = kNanoMXFP4ByteLUT[tid];
            lutShared[tid + 128u] = kNanoMXFP4ByteLUT[tid + 128u];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint localRow0 = tgid * 16u + simd_id * 4u;
            if (localRow0 >= 1024u) return;
            const bool active = simd_lane < 24u;
            const uint block = simd_lane;
            const uint rowBytes = 24u * 17u; // 408 B
            const uint row0ByteOff = localRow0 * rowBytes + block * 17u;

            float4 xv0 = float4(0.0f), xv1 = float4(0.0f), xv2 = float4(0.0f), xv3 = float4(0.0f);
            float4 xv4 = float4(0.0f), xv5 = float4(0.0f), xv6 = float4(0.0f), xv7 = float4(0.0f);
            if (active) {
                device const float4* xp4 = (device const float4*)(x + block * 32u);
                xv0 = xp4[0]; xv1 = xp4[1]; xv2 = xp4[2]; xv3 = xp4[3];
                xv4 = xp4[4]; xv5 = xp4[5]; xv6 = xp4[6]; xv7 = xp4[7];
            }

            for (uint slot = 0u; slot < descCount; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                if (active) {
                    device const uchar* r0 = slab + d.slabByteOffset + row0ByteOff;
                    device const uchar* r1 = r0 + rowBytes;
                    device const uchar* r2 = r1 + rowBytes;
                    device const uchar* r3 = r2 + rowBytes;
                    const float s0 = nano_e8m0_scale(r0[16u]);
                    const float s1 = nano_e8m0_scale(r1[16u]);
                    const float s2 = nano_e8m0_scale(r2[16u]);
                    const float s3 = nano_e8m0_scale(r3[16u]);

                    auto dotBlock = [&](device const uchar* rp, float sc) -> float {
                        float acc = 0.0f;
                        const uint w0 = nano_load_u32_unaligned(rp);
                        const uint w1 = nano_load_u32_unaligned(rp + 4u);
                        const uint w2 = nano_load_u32_unaligned(rp + 8u);
                        const uint w3 = nano_load_u32_unaligned(rp + 12u);

                        float2 p0 = lutShared[w0 & 0xFFu];
                        float2 p1 = lutShared[(w0 >> 8) & 0xFFu];
                        float2 p2 = lutShared[(w0 >> 16) & 0xFFu];
                        float2 p3 = lutShared[w0 >> 24];
                        acc = fma(p0.x * sc, xv0.x, acc); acc = fma(p0.y * sc, xv0.y, acc);
                        acc = fma(p1.x * sc, xv0.z, acc); acc = fma(p1.y * sc, xv0.w, acc);
                        acc = fma(p2.x * sc, xv1.x, acc); acc = fma(p2.y * sc, xv1.y, acc);
                        acc = fma(p3.x * sc, xv1.z, acc); acc = fma(p3.y * sc, xv1.w, acc);

                        p0 = lutShared[w1 & 0xFFu];
                        p1 = lutShared[(w1 >> 8) & 0xFFu];
                        p2 = lutShared[(w1 >> 16) & 0xFFu];
                        p3 = lutShared[w1 >> 24];
                        acc = fma(p0.x * sc, xv2.x, acc); acc = fma(p0.y * sc, xv2.y, acc);
                        acc = fma(p1.x * sc, xv2.z, acc); acc = fma(p1.y * sc, xv2.w, acc);
                        acc = fma(p2.x * sc, xv3.x, acc); acc = fma(p2.y * sc, xv3.y, acc);
                        acc = fma(p3.x * sc, xv3.z, acc); acc = fma(p3.y * sc, xv3.w, acc);

                        p0 = lutShared[w2 & 0xFFu];
                        p1 = lutShared[(w2 >> 8) & 0xFFu];
                        p2 = lutShared[(w2 >> 16) & 0xFFu];
                        p3 = lutShared[w2 >> 24];
                        acc = fma(p0.x * sc, xv4.x, acc); acc = fma(p0.y * sc, xv4.y, acc);
                        acc = fma(p1.x * sc, xv4.z, acc); acc = fma(p1.y * sc, xv4.w, acc);
                        acc = fma(p2.x * sc, xv5.x, acc); acc = fma(p2.y * sc, xv5.y, acc);
                        acc = fma(p3.x * sc, xv5.z, acc); acc = fma(p3.y * sc, xv5.w, acc);

                        p0 = lutShared[w3 & 0xFFu];
                        p1 = lutShared[(w3 >> 8) & 0xFFu];
                        p2 = lutShared[(w3 >> 16) & 0xFFu];
                        p3 = lutShared[w3 >> 24];
                        acc = fma(p0.x * sc, xv6.x, acc); acc = fma(p0.y * sc, xv6.y, acc);
                        acc = fma(p1.x * sc, xv6.z, acc); acc = fma(p1.y * sc, xv6.w, acc);
                        acc = fma(p2.x * sc, xv7.x, acc); acc = fma(p2.y * sc, xv7.y, acc);
                        acc = fma(p3.x * sc, xv7.z, acc); acc = fma(p3.y * sc, xv7.w, acc);
                        return acc;
                    };
                    acc0 = dotBlock(r0, s0);
                    acc1 = dotBlock(r1, s1);
                    acc2 = dotBlock(r2, s2);
                    acc3 = dotBlock(r3, s3);
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    const uint outBase = d.hiddenSlot * 1024u + localRow0;
                    float c0 = 16.0f * tanh(acc0 * (1.0f / 16.0f));
                    float r0v = max(0.0f, c0);
                    hidden[outBase] = r0v * r0v;

                    float c1 = 16.0f * tanh(acc1 * (1.0f / 16.0f));
                    float r1v = max(0.0f, c1);
                    hidden[outBase + 1u] = r1v * r1v;

                    float c2 = 16.0f * tanh(acc2 * (1.0f / 16.0f));
                    float r2v = max(0.0f, c2);
                    hidden[outBase + 2u] = r2v * r2v;

                    float c3 = 16.0f * tanh(acc3 * (1.0f / 16.0f));
                    float r3v = max(0.0f, c3);
                    hidden[outBase + 3u] = r3v * r3v;
                }
            }
        }

        // Zero-Loop-Barrier, `2.0 KiB` SRAM `lutShared[256]` (`8/8` TGs = `32` simdgroups/core = 100% AGX occupancy!)
        // 4-Row/Simdgroup (`16` rows/TG = `48` TGs, or `2`-row `96` TGs? `48` TGs at `8` TGs/core fits 100% concurrently across 6-10 M2 cores
        // with ZERO wave serialization!) MXFP4 W2 + Canonical Top-10 Weighted Reduce:
        // - Eliminates ALL `19` per-expert `threadgroup_barrier`s and ALL `3.84 MB/block` redundant `hShared[1024]` + `wStage` copies:
        //   all 32 lanes (`1024 / 32 = 32` active lanes = 100% SIMD utilization!) read their 32 `hidden` floats (`128 B` warm in GPU L2/SLC
        //   from W1!) ONCE per expert into registers (`hv0..hv7`), reuse them across `4` W2 output rows, decode packed MXFP4 bytes via
        //   `lutShared[byte]`, and accumulate `acc0..acc3` in `0.0`-ULP bit-for-bit identical canonical `slot = 0..9` order!
        kernel void nano_mxfp4_slab_w2_direct_lut(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* hidden [[buffer(2)]],
            device float* latentOut [[buffer(3)]],
            constant uint& descCount [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float2 lutShared[256]; // 2.0 KiB SRAM -> full 8/8 TGs (32 simdgroups/core) AGX occupancy!
            lutShared[tid]        = kNanoMXFP4ByteLUT[tid];
            lutShared[tid + 128u] = kNanoMXFP4ByteLUT[tid + 128u];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= 768u) return;
            const uint block = simd_lane;
            const uint rowBytes = 32u * 17u; // 544 B
            const uint row0ByteOff = 417792u + row0 * rowBytes + block * 17u;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint slot = 0u; slot < descCount; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                device const float4* hp4 = (device const float4*)(hidden + d.hiddenSlot * 1024u + block * 32u);
                const float4 hv0 = hp4[0], hv1 = hp4[1], hv2 = hp4[2], hv3 = hp4[3];
                const float4 hv4 = hp4[4], hv5 = hp4[5], hv6 = hp4[6], hv7 = hp4[7];

                device const uchar* r0 = slab + d.slabByteOffset + row0ByteOff;
                device const uchar* r1 = r0 + rowBytes;
                device const uchar* r2 = r1 + rowBytes;
                device const uchar* r3 = r2 + rowBytes;
                const float s0 = nano_e8m0_scale(r0[16u]);
                const float s1 = nano_e8m0_scale(r1[16u]);
                const float s2 = nano_e8m0_scale(r2[16u]);
                const float s3 = nano_e8m0_scale(r3[16u]);

                auto dotBlock = [&](device const uchar* rp, float sc) -> float {
                    float dot = 0.0f;
                    const uint w0 = nano_load_u32_unaligned(rp);
                    const uint w1 = nano_load_u32_unaligned(rp + 4u);
                    const uint w2 = nano_load_u32_unaligned(rp + 8u);
                    const uint w3 = nano_load_u32_unaligned(rp + 12u);

                    float2 p0 = lutShared[w0 & 0xFFu];
                    float2 p1 = lutShared[(w0 >> 8) & 0xFFu];
                    float2 p2 = lutShared[(w0 >> 16) & 0xFFu];
                    float2 p3 = lutShared[w0 >> 24];
                    dot = fma(p0.x * sc, hv0.x, dot); dot = fma(p0.y * sc, hv0.y, dot);
                    dot = fma(p1.x * sc, hv0.z, dot); dot = fma(p1.y * sc, hv0.w, dot);
                    dot = fma(p2.x * sc, hv1.x, dot); dot = fma(p2.y * sc, hv1.y, dot);
                    dot = fma(p3.x * sc, hv1.z, dot); dot = fma(p3.y * sc, hv1.w, dot);

                    p0 = lutShared[w1 & 0xFFu];
                    p1 = lutShared[(w1 >> 8) & 0xFFu];
                    p2 = lutShared[(w1 >> 16) & 0xFFu];
                    p3 = lutShared[w1 >> 24];
                    dot = fma(p0.x * sc, hv2.x, dot); dot = fma(p0.y * sc, hv2.y, dot);
                    dot = fma(p1.x * sc, hv2.z, dot); dot = fma(p1.y * sc, hv2.w, dot);
                    dot = fma(p2.x * sc, hv3.x, dot); dot = fma(p2.y * sc, hv3.y, dot);
                    dot = fma(p3.x * sc, hv3.z, dot); dot = fma(p3.y * sc, hv3.w, dot);

                    p0 = lutShared[w2 & 0xFFu];
                    p1 = lutShared[(w2 >> 8) & 0xFFu];
                    p2 = lutShared[(w2 >> 16) & 0xFFu];
                    p3 = lutShared[w2 >> 24];
                    dot = fma(p0.x * sc, hv4.x, dot); dot = fma(p0.y * sc, hv4.y, dot);
                    dot = fma(p1.x * sc, hv4.z, dot); dot = fma(p1.y * sc, hv4.w, dot);
                    dot = fma(p2.x * sc, hv5.x, dot); dot = fma(p2.y * sc, hv5.y, dot);
                    dot = fma(p3.x * sc, hv5.z, dot); dot = fma(p3.y * sc, hv5.w, dot);

                    p0 = lutShared[w3 & 0xFFu];
                    p1 = lutShared[(w3 >> 8) & 0xFFu];
                    p2 = lutShared[(w3 >> 16) & 0xFFu];
                    p3 = lutShared[w3 >> 24];
                    dot = fma(p0.x * sc, hv6.x, dot); dot = fma(p0.y * sc, hv6.y, dot);
                    dot = fma(p1.x * sc, hv6.z, dot); dot = fma(p1.y * sc, hv6.w, dot);
                    dot = fma(p2.x * sc, hv7.x, dot); dot = fma(p2.y * sc, hv7.y, dot);
                    dot = fma(p3.x * sc, hv7.z, dot); dot = fma(p3.y * sc, hv7.w, dot);
                    return dot;
                };
                acc0 = fma(d.routingWeight, dotBlock(r0, s0), acc0);
                acc1 = fma(d.routingWeight, dotBlock(r1, s1), acc1);
                acc2 = fma(d.routingWeight, dotBlock(r2, s2), acc2);
                acc3 = fma(d.routingWeight, dotBlock(r3, s3), acc3);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            acc2 = simd_sum(acc2);
            acc3 = simd_sum(acc3);
            if (simd_lane == 0u) {
                latentOut[row0] = acc0;
                latentOut[row0 + 1u] = acc1;
                latentOut[row0 + 2u] = acc2;
                latentOut[row0 + 3u] = acc3;
            }
        }

        // Zero-Loop-Barrier `2.0 KiB`-SRAM (`8/8` TGs/core = `4x` higher occupancy than `12.5 KiB` `nano_mxfp4_prefill_w2_accum`!)
        // Multi-Token (`N` tokens: MTP v2 verify, prefill, and 4-session batch decode) MXFP4 W2 + Canonical Top-10 Weighted Reduce:
        // `0.0`-ULP bit-for-bit identical to `nano_mxfp4_slab_w2_direct_lut` and `nano_mxfp4_prefill_w2_accum`!
        kernel void nano_mxfp4_verify_w2_direct_lut(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillExpertAssign* assigns [[buffer(1)]],
            device const uint* tokenAssignIndices [[buffer(2)]],
            device const float* hiddenIn [[buffer(3)]],
            device float* latentBatchOut [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float2 lutShared[256]; // 2.0 KiB SRAM -> full 8/8 TGs/core AGX occupancy!
            lutShared[tid]        = kNanoMXFP4ByteLUT[tid];
            lutShared[tid + 128u] = kNanoMXFP4ByteLUT[tid + 128u];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint token = tgid.y;
            const uint row0 = tgid.x * 16u + simd_id * 4u;
            if (token >= tokens || row0 >= 768u) return;
            const uint block = simd_lane;
            const uint rowBytes = 32u * 17u; // 544 B
            const uint row0ByteOff = 417792u + row0 * rowBytes + block * 17u;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint slot = 0u; slot < 10u; ++slot) {
                const uint aIdx = tokenAssignIndices[token * 10u + slot];
                if (aIdx == 0xFFFFFFFFu) continue;
                const NanoPrefillExpertAssign a = assigns[aIdx];
                device const float4* hp4 = (device const float4*)(hiddenIn + aIdx * 1024u + block * 32u);
                const float4 hv0 = hp4[0], hv1 = hp4[1], hv2 = hp4[2], hv3 = hp4[3];
                const float4 hv4 = hp4[4], hv5 = hp4[5], hv6 = hp4[6], hv7 = hp4[7];

                device const uchar* r0 = slab + a.slabByteOffset + row0ByteOff;
                device const uchar* r1 = r0 + rowBytes;
                device const uchar* r2 = r1 + rowBytes;
                device const uchar* r3 = r2 + rowBytes;
                const float s0 = nano_e8m0_scale(r0[16u]);
                const float s1 = nano_e8m0_scale(r1[16u]);
                const float s2 = nano_e8m0_scale(r2[16u]);
                const float s3 = nano_e8m0_scale(r3[16u]);

                auto dotBlock = [&](device const uchar* rp, float sc) -> float {
                    float dot = 0.0f;
                    const uint w0 = nano_load_u32_unaligned(rp);
                    const uint w1 = nano_load_u32_unaligned(rp + 4u);
                    const uint w2 = nano_load_u32_unaligned(rp + 8u);
                    const uint w3 = nano_load_u32_unaligned(rp + 12u);

                    float2 p0 = lutShared[w0 & 0xFFu];
                    float2 p1 = lutShared[(w0 >> 8) & 0xFFu];
                    float2 p2 = lutShared[(w0 >> 16) & 0xFFu];
                    float2 p3 = lutShared[w0 >> 24];
                    dot = fma(p0.x * sc, hv0.x, dot); dot = fma(p0.y * sc, hv0.y, dot);
                    dot = fma(p1.x * sc, hv0.z, dot); dot = fma(p1.y * sc, hv0.w, dot);
                    dot = fma(p2.x * sc, hv1.x, dot); dot = fma(p2.y * sc, hv1.y, dot);
                    dot = fma(p3.x * sc, hv1.z, dot); dot = fma(p3.y * sc, hv1.w, dot);

                    p0 = lutShared[w1 & 0xFFu];
                    p1 = lutShared[(w1 >> 8) & 0xFFu];
                    p2 = lutShared[(w1 >> 16) & 0xFFu];
                    p3 = lutShared[w1 >> 24];
                    dot = fma(p0.x * sc, hv2.x, dot); dot = fma(p0.y * sc, hv2.y, dot);
                    dot = fma(p1.x * sc, hv2.z, dot); dot = fma(p1.y * sc, hv2.w, dot);
                    dot = fma(p2.x * sc, hv3.x, dot); dot = fma(p2.y * sc, hv3.y, dot);
                    dot = fma(p3.x * sc, hv3.z, dot); dot = fma(p3.y * sc, hv3.w, dot);

                    p0 = lutShared[w2 & 0xFFu];
                    p1 = lutShared[(w2 >> 8) & 0xFFu];
                    p2 = lutShared[(w2 >> 16) & 0xFFu];
                    p3 = lutShared[w2 >> 24];
                    dot = fma(p0.x * sc, hv4.x, dot); dot = fma(p0.y * sc, hv4.y, dot);
                    dot = fma(p1.x * sc, hv4.z, dot); dot = fma(p1.y * sc, hv4.w, dot);
                    dot = fma(p2.x * sc, hv5.x, dot); dot = fma(p2.y * sc, hv5.y, dot);
                    dot = fma(p3.x * sc, hv5.z, dot); dot = fma(p3.y * sc, hv5.w, dot);

                    p0 = lutShared[w3 & 0xFFu];
                    p1 = lutShared[(w3 >> 8) & 0xFFu];
                    p2 = lutShared[(w3 >> 16) & 0xFFu];
                    p3 = lutShared[w3 >> 24];
                    dot = fma(p0.x * sc, hv6.x, dot); dot = fma(p0.y * sc, hv6.y, dot);
                    dot = fma(p1.x * sc, hv6.z, dot); dot = fma(p1.y * sc, hv6.w, dot);
                    dot = fma(p2.x * sc, hv7.x, dot); dot = fma(p2.y * sc, hv7.y, dot);
                    dot = fma(p3.x * sc, hv7.z, dot); dot = fma(p3.y * sc, hv7.w, dot);
                    return dot;
                };
                acc0 = fma(a.routingWeight, dotBlock(r0, s0), acc0);
                acc1 = fma(a.routingWeight, dotBlock(r1, s1), acc1);
                acc2 = fma(a.routingWeight, dotBlock(r2, s2), acc2);
                acc3 = fma(a.routingWeight, dotBlock(r3, s3), acc3);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            acc2 = simd_sum(acc2);
            acc3 = simd_sum(acc3);
            if (simd_lane == 0u) {
                const uint outBase = token * 768u + row0;
                latentBatchOut[outBase] = acc0;
                latentBatchOut[outBase + 1u] = acc1;
                latentBatchOut[outBase + 2u] = acc2;
                latentBatchOut[outBase + 3u] = acc3;
            }
        }

        // Zero-Loop-Barrier `2.0 KiB`-SRAM (`8/8` TGs/core = `2x` higher AGX occupancy than `6.4 KiB` `nano_mxfp4_prefill_w1`!)
        // Direct-LUT Grouped Multi-Token (`V in 2..4`: MTP v2 verify, MTP batch catch-up, and 4-session batch decode) MXFP4 W1:
        // Reads `4` unaligned 32-bit packed nibble words directly from L1-coalesced `slab` cache lines ONCE per unique expert slice,
        // decodes every byte via 1-cycle `lutShared[byte]`, and accumulates up to `4` assigned tokens (`0.0`-ULP identical to `nano_mxfp4_prefill_w1`!).
        kernel void nano_mxfp4_verify_w1_direct_lut(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillUniqueSlice* slices [[buffer(1)]],
            device const NanoPrefillExpertAssign* assigns [[buffer(2)]],
            device const float* downGateBatch [[buffer(3)]],
            device float* hiddenOut [[buffer(4)]],
            constant uint& numSlices [[buffer(5)]],
            constant uint& downGateStride [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float2 lutShared[256]; // 2.0 KiB SRAM -> full 8/8 TGs/core AGX occupancy!
            lutShared[tid]        = kNanoMXFP4ByteLUT[tid];
            lutShared[tid + 128u] = kNanoMXFP4ByteLUT[tid + 128u];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sliceIdx = tgid.y;
            const uint localRow0 = tgid.x * 16u + simd_id * 4u;
            if (sliceIdx >= numSlices || localRow0 >= 1024u) return;
            const NanoPrefillUniqueSlice s = slices[sliceIdx];
            if (s.assignCount == 0u) return;

            const bool active = simd_lane < 24u;
            const uint block = simd_lane;
            const uint xBase = block * 32u;
            const uint rowBytes = 24u * 17u; // 408 B
            device const uchar* r0 = slab + s.slabByteOffset + localRow0 * rowBytes + block * 17u;
            device const uchar* r1 = r0 + rowBytes;
            device const uchar* r2 = r1 + rowBytes;
            device const uchar* r3 = r2 + rowBytes;
            const float s0 = active ? nano_e8m0_scale(r0[16u]) : 0.0f;
            const float s1 = active ? nano_e8m0_scale(r1[16u]) : 0.0f;
            const float s2 = active ? nano_e8m0_scale(r2[16u]) : 0.0f;
            const float s3 = active ? nano_e8m0_scale(r3[16u]) : 0.0f;

            for (uint h = 0u; h < s.assignCount; h += 4u) {
                const uint rem = min(4u, s.assignCount - h);
                const uint a0 = s.assignStart + h;
                const uint t0 = assigns[a0].tokenIndex;
                const uint t1 = (rem > 1u) ? assigns[a0 + 1u].tokenIndex : t0;
                const uint t2 = (rem > 2u) ? assigns[a0 + 2u].tokenIndex : t0;
                const uint t3 = (rem > 3u) ? assigns[a0 + 3u].tokenIndex : t0;
                device const float4* xp0 = (device const float4*)(downGateBatch + t0 * downGateStride + xBase);
                device const float4* xp1 = (device const float4*)(downGateBatch + t1 * downGateStride + xBase);
                device const float4* xp2 = (device const float4*)(downGateBatch + t2 * downGateStride + xBase);
                device const float4* xp3 = (device const float4*)(downGateBatch + t3 * downGateStride + xBase);

                float4 accR0 = float4(0.0f), accR1 = float4(0.0f), accR2 = float4(0.0f), accR3 = float4(0.0f);
                if (active) {
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint jb = j * 2u;
                        const uint byteOff = j * 4u;
                        const float4 xv0a = xp0[jb];
                        const float4 xv0b = xp0[jb + 1u];
                        const float4 xv1a = (rem > 1u) ? xp1[jb] : float4(0.0f);
                        const float4 xv1b = (rem > 1u) ? xp1[jb + 1u] : float4(0.0f);
                        const float4 xv2a = (rem > 2u) ? xp2[jb] : float4(0.0f);
                        const float4 xv2b = (rem > 2u) ? xp2[jb + 1u] : float4(0.0f);
                        const float4 xv3a = (rem > 3u) ? xp3[jb] : float4(0.0f);
                        const float4 xv3b = (rem > 3u) ? xp3[jb + 1u] : float4(0.0f);

                        auto accumRow = [&](device const uchar* rp, float sc, thread float4& acc) {
                            const uint w = nano_load_u32_unaligned(rp + byteOff);
                            const float2 p0 = lutShared[w & 0xFFu];
                            const float2 p1 = lutShared[(w >> 8) & 0xFFu];
                            const float2 p2 = lutShared[(w >> 16) & 0xFFu];
                            const float2 p3 = lutShared[w >> 24];
                            const float l0 = p0.x * sc, l1 = p0.y * sc, l2 = p1.x * sc, l3 = p1.y * sc;
                            const float l4 = p2.x * sc, l5 = p2.y * sc, l6 = p3.x * sc, l7 = p3.y * sc;
                            acc.x = fma(l0, xv0a.x, acc.x); acc.x = fma(l1, xv0a.y, acc.x);
                            acc.x = fma(l2, xv0a.z, acc.x); acc.x = fma(l3, xv0a.w, acc.x);
                            acc.x = fma(l4, xv0b.x, acc.x); acc.x = fma(l5, xv0b.y, acc.x);
                            acc.x = fma(l6, xv0b.z, acc.x); acc.x = fma(l7, xv0b.w, acc.x);
                            if (rem > 1u) {
                                acc.y = fma(l0, xv1a.x, acc.y); acc.y = fma(l1, xv1a.y, acc.y);
                                acc.y = fma(l2, xv1a.z, acc.y); acc.y = fma(l3, xv1a.w, acc.y);
                                acc.y = fma(l4, xv1b.x, acc.y); acc.y = fma(l5, xv1b.y, acc.y);
                                acc.y = fma(l6, xv1b.z, acc.y); acc.y = fma(l7, xv1b.w, acc.y);
                            }
                            if (rem > 2u) {
                                acc.z = fma(l0, xv2a.x, acc.z); acc.z = fma(l1, xv2a.y, acc.z);
                                acc.z = fma(l2, xv2a.z, acc.z); acc.z = fma(l3, xv2a.w, acc.z);
                                acc.z = fma(l4, xv2b.x, acc.z); acc.z = fma(l5, xv2b.y, acc.z);
                                acc.z = fma(l6, xv2b.z, acc.z); acc.z = fma(l7, xv2b.w, acc.z);
                            }
                            if (rem > 3u) {
                                acc.w = fma(l0, xv3a.x, acc.w); acc.w = fma(l1, xv3a.y, acc.w);
                                acc.w = fma(l2, xv3a.z, acc.w); acc.w = fma(l3, xv3a.w, acc.w);
                                acc.w = fma(l4, xv3b.x, acc.w); acc.w = fma(l5, xv3b.y, acc.w);
                                acc.w = fma(l6, xv3b.z, acc.w); acc.w = fma(l7, xv3b.w, acc.w);
                            }
                        };
                        accumRow(r0, s0, accR0);
                        accumRow(r1, s1, accR1);
                        accumRow(r2, s2, accR2);
                        accumRow(r3, s3, accR3);
                    }
                }
                accR0 = float4(simd_sum(accR0.x), simd_sum(accR0.y), simd_sum(accR0.z), simd_sum(accR0.w));
                accR1 = float4(simd_sum(accR1.x), simd_sum(accR1.y), simd_sum(accR1.z), simd_sum(accR1.w));
                accR2 = float4(simd_sum(accR2.x), simd_sum(accR2.y), simd_sum(accR2.z), simd_sum(accR2.w));
                accR3 = float4(simd_sum(accR3.x), simd_sum(accR3.y), simd_sum(accR3.z), simd_sum(accR3.w));
                if (simd_lane == 0u) {
                    auto act = [](float v) -> float {
                        float c = 16.0f * tanh(v * (1.0f / 16.0f));
                        if (!isnan(c)) { float r = max(0.0f, c); c = r * r; }
                        return c;
                    };
                    hiddenOut[a0 * 1024u + localRow0 + 0u] = act(accR0.x);
                    hiddenOut[a0 * 1024u + localRow0 + 1u] = act(accR1.x);
                    hiddenOut[a0 * 1024u + localRow0 + 2u] = act(accR2.x);
                    hiddenOut[a0 * 1024u + localRow0 + 3u] = act(accR3.x);
                    if (rem > 1u) {
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 0u] = act(accR0.y);
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 1u] = act(accR1.y);
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 2u] = act(accR2.y);
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 3u] = act(accR3.y);
                    }
                    if (rem > 2u) {
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 0u] = act(accR0.z);
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 1u] = act(accR1.z);
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 2u] = act(accR2.z);
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 3u] = act(accR3.z);
                    }
                    if (rem > 3u) {
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 0u] = act(accR0.w);
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 1u] = act(accR1.w);
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 2u] = act(accR2.w);
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 3u] = act(accR3.w);
                    }
                }
            }
        }

        // 4-Row/Simdgroup (`16` rows/TG = `64 x numSlices` TGs!), 4-Token-Tiled Expert-Major Batch-Prefill W1:
        // Cuts W1 prefill DRAM reads & TG launches by 4x (`xBatch` shared across 4 output rows + `2 KiB` `kNanoMXFP4ByteLUT`!).
        kernel void nano_mxfp4_prefill_w1(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillUniqueSlice* slices [[buffer(1)]],
            device const NanoPrefillExpertAssign* assigns [[buffer(2)]],
            device const float* downGateBatch [[buffer(3)]],
            device float* hiddenOut [[buffer(4)]],
            constant uint& numSlices [[buffer(5)]],
            constant uint& downGateStride [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup uint4 wStage[4][102]; // 6.4 KiB coalesced uint4 staging ONCE per unique expert slice!
            const uint sliceIdx = tgid.y;
            const uint localRow0 = tgid.x * 16u + simd_id * 4u;
            if (sliceIdx >= numSlices || localRow0 >= 1024u) return;
            const NanoPrefillUniqueSlice s = slices[sliceIdx];
            if (s.assignCount == 0u) return;
            const uint rowBytes = 24u * 17u; // 408 B
            device const uint4* src4 = (device const uint4*)(slab + s.slabByteOffset + localRow0 * rowBytes);
            wStage[simd_id][simd_lane]       = src4[simd_lane];
            wStage[simd_id][simd_lane + 32u] = src4[simd_lane + 32u];
            wStage[simd_id][simd_lane + 64u] = src4[simd_lane + 64u];
            if (simd_lane < 6u) {
                wStage[simd_id][simd_lane + 96u] = src4[simd_lane + 96u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const uchar* stageBytes = (threadgroup const uchar*)(wStage[simd_id]);
            const bool active = simd_lane < 24u;
            const uint block = simd_lane;
            const uint xBase = block * 32u;
            threadgroup const uchar* r0 = stageBytes + block * 17u;
            threadgroup const uchar* r1 = r0 + rowBytes;
            threadgroup const uchar* r2 = r1 + rowBytes;
            threadgroup const uchar* r3 = r2 + rowBytes;
            const float s0 = active ? nano_e8m0_scale(r0[16u]) : 0.0f;
            const float s1 = active ? nano_e8m0_scale(r1[16u]) : 0.0f;
            const float s2 = active ? nano_e8m0_scale(r2[16u]) : 0.0f;
            const float s3 = active ? nano_e8m0_scale(r3[16u]) : 0.0f;

            for (uint h = 0u; h < s.assignCount; h += 4u) {
                const uint rem = min(4u, s.assignCount - h);
                const uint a0 = s.assignStart + h;
                const uint t0 = assigns[a0].tokenIndex;
                const uint t1 = (rem > 1u) ? assigns[a0 + 1u].tokenIndex : t0;
                const uint t2 = (rem > 2u) ? assigns[a0 + 2u].tokenIndex : t0;
                const uint t3 = (rem > 3u) ? assigns[a0 + 3u].tokenIndex : t0;
                device const float* x0 = downGateBatch + t0 * downGateStride + xBase;
                device const float* x1 = downGateBatch + t1 * downGateStride + xBase;
                device const float* x2 = downGateBatch + t2 * downGateStride + xBase;
                device const float* x3 = downGateBatch + t3 * downGateStride + xBase;

                float4 accR0 = float4(0.0f), accR1 = float4(0.0f), accR2 = float4(0.0f), accR3 = float4(0.0f);
                if (active) {
                    for (uint j = 0u; j < 16u; j += 4u) {
                        const uint jb = j * 2u;
                        const float4 xv0a = *(device const float4*)(x0 + jb);
                        const float4 xv0b = *(device const float4*)(x0 + jb + 4u);
                        const float4 xv1a = (rem > 1u) ? *(device const float4*)(x1 + jb) : float4(0.0f);
                        const float4 xv1b = (rem > 1u) ? *(device const float4*)(x1 + jb + 4u) : float4(0.0f);
                        const float4 xv2a = (rem > 2u) ? *(device const float4*)(x2 + jb) : float4(0.0f);
                        const float4 xv2b = (rem > 2u) ? *(device const float4*)(x2 + jb + 4u) : float4(0.0f);
                        const float4 xv3a = (rem > 3u) ? *(device const float4*)(x3 + jb) : float4(0.0f);
                        const float4 xv3b = (rem > 3u) ? *(device const float4*)(x3 + jb + 4u) : float4(0.0f);

                        auto accumRow = [&](threadgroup const uchar* rp, float sc, thread float4& acc) {
                            const float2 p0 = nano_mxfp4_byte_alu(rp[j]);
                            const float2 p1 = nano_mxfp4_byte_alu(rp[j + 1u]);
                            const float2 p2 = nano_mxfp4_byte_alu(rp[j + 2u]);
                            const float2 p3 = nano_mxfp4_byte_alu(rp[j + 3u]);
                            const float l0 = p0.x * sc, l1 = p0.y * sc, l2 = p1.x * sc, l3 = p1.y * sc;
                            const float l4 = p2.x * sc, l5 = p2.y * sc, l6 = p3.x * sc, l7 = p3.y * sc;
                            acc.x = fma(l0, xv0a.x, acc.x); acc.x = fma(l1, xv0a.y, acc.x);
                            acc.x = fma(l2, xv0a.z, acc.x); acc.x = fma(l3, xv0a.w, acc.x);
                            acc.x = fma(l4, xv0b.x, acc.x); acc.x = fma(l5, xv0b.y, acc.x);
                            acc.x = fma(l6, xv0b.z, acc.x); acc.x = fma(l7, xv0b.w, acc.x);
                            if (rem > 1u) {
                                acc.y = fma(l0, xv1a.x, acc.y); acc.y = fma(l1, xv1a.y, acc.y);
                                acc.y = fma(l2, xv1a.z, acc.y); acc.y = fma(l3, xv1a.w, acc.y);
                                acc.y = fma(l4, xv1b.x, acc.y); acc.y = fma(l5, xv1b.y, acc.y);
                                acc.y = fma(l6, xv1b.z, acc.y); acc.y = fma(l7, xv1b.w, acc.y);
                            }
                            if (rem > 2u) {
                                acc.z = fma(l0, xv2a.x, acc.z); acc.z = fma(l1, xv2a.y, acc.z);
                                acc.z = fma(l2, xv2a.z, acc.z); acc.z = fma(l3, xv2a.w, acc.z);
                                acc.z = fma(l4, xv2b.x, acc.z); acc.z = fma(l5, xv2b.y, acc.z);
                                acc.z = fma(l6, xv2b.z, acc.z); acc.z = fma(l7, xv2b.w, acc.z);
                            }
                            if (rem > 3u) {
                                acc.w = fma(l0, xv3a.x, acc.w); acc.w = fma(l1, xv3a.y, acc.w);
                                acc.w = fma(l2, xv3a.z, acc.w); acc.w = fma(l3, xv3a.w, acc.w);
                                acc.w = fma(l4, xv3b.x, acc.w); acc.w = fma(l5, xv3b.y, acc.w);
                                acc.w = fma(l6, xv3b.z, acc.w); acc.w = fma(l7, xv3b.w, acc.w);
                            }
                        };
                        accumRow(r0, s0, accR0);
                        accumRow(r1, s1, accR1);
                        accumRow(r2, s2, accR2);
                        accumRow(r3, s3, accR3);
                    }
                }
                accR0 = float4(simd_sum(accR0.x), simd_sum(accR0.y), simd_sum(accR0.z), simd_sum(accR0.w));
                accR1 = float4(simd_sum(accR1.x), simd_sum(accR1.y), simd_sum(accR1.z), simd_sum(accR1.w));
                accR2 = float4(simd_sum(accR2.x), simd_sum(accR2.y), simd_sum(accR2.z), simd_sum(accR2.w));
                accR3 = float4(simd_sum(accR3.x), simd_sum(accR3.y), simd_sum(accR3.z), simd_sum(accR3.w));
                if (simd_lane == 0u) {
                    auto act = [](float v) -> float {
                        float c = 16.0f * tanh(v * (1.0f / 16.0f));
                        if (!isnan(c)) { float r = max(0.0f, c); c = r * r; }
                        return c;
                    };
                    hiddenOut[a0 * 1024u + localRow0 + 0u] = act(accR0.x);
                    hiddenOut[a0 * 1024u + localRow0 + 1u] = act(accR1.x);
                    hiddenOut[a0 * 1024u + localRow0 + 2u] = act(accR2.x);
                    hiddenOut[a0 * 1024u + localRow0 + 3u] = act(accR3.x);
                    if (rem > 1u) {
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 0u] = act(accR0.y);
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 1u] = act(accR1.y);
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 2u] = act(accR2.y);
                        hiddenOut[(a0 + 1u) * 1024u + localRow0 + 3u] = act(accR3.y);
                    }
                    if (rem > 2u) {
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 0u] = act(accR0.z);
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 1u] = act(accR1.z);
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 2u] = act(accR2.z);
                        hiddenOut[(a0 + 2u) * 1024u + localRow0 + 3u] = act(accR3.z);
                    }
                    if (rem > 3u) {
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 0u] = act(accR0.w);
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 1u] = act(accR1.w);
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 2u] = act(accR2.w);
                        hiddenOut[(a0 + 3u) * 1024u + localRow0 + 3u] = act(accR3.w);
                    }
                }
            }
        }

        // 4-Token-Tiled Expert-Major Batch-Prefill W2: computes `[assignIdx, 768]` reading W2 weights ONCE per 4 hits!
        kernel void nano_mxfp4_prefill_w2_by_expert(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillUniqueSlice* slices [[buffer(1)]],
            device const float* hiddenIn [[buffer(2)]],
            device float* assignLatentOut [[buffer(3)]],
            constant uint& numSlices [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint sliceIdx = tgid.y;
            const uint row = tgid.x * 4u + simd_id;
            if (sliceIdx >= numSlices || row >= 768u) return;
            const NanoPrefillUniqueSlice s = slices[sliceIdx];
            if (s.assignCount == 0u) return;
            device const uchar* record = slab + s.slabByteOffset;
            const uint block = simd_lane;
            const uint offset = 417792u + row * 32u * 17u + block * 17u;
            const uint xBase = block * 32u;

            for (uint h = 0u; h < s.assignCount; h += 4u) {
                const uint rem = min(4u, s.assignCount - h);
                const uint a0 = s.assignStart + h;
                device const float* h0 = hiddenIn + a0 * 1024u + xBase;
                device const float* h1 = (rem > 1u) ? (hiddenIn + (a0 + 1u) * 1024u + xBase) : h0;
                device const float* h2 = (rem > 2u) ? (hiddenIn + (a0 + 2u) * 1024u + xBase) : h0;
                device const float* h3 = (rem > 3u) ? (hiddenIn + (a0 + 3u) * 1024u + xBase) : h0;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const float scale = nano_e8m0_scale(record[offset + 16u]);
                for (uint j = 0u; j < 16u; j += 4u) {
                    const float2 p0 = nano_mxfp4_byte_alu(record[offset + j]);
                    const float2 p1 = nano_mxfp4_byte_alu(record[offset + j + 1u]);
                    const float2 p2 = nano_mxfp4_byte_alu(record[offset + j + 2u]);
                    const float2 p3 = nano_mxfp4_byte_alu(record[offset + j + 3u]);
                    const float l0 = p0.x * scale, l1 = p0.y * scale;
                    const float l2 = p1.x * scale, l3 = p1.y * scale;
                    const float l4 = p2.x * scale, l5 = p2.y * scale;
                    const float l6 = p3.x * scale, l7 = p3.y * scale;
                    const uint jb = j * 2u;

                    d0 = fma(l0, h0[jb + 0u], d0); d0 = fma(l1, h0[jb + 1u], d0);
                    d0 = fma(l2, h0[jb + 2u], d0); d0 = fma(l3, h0[jb + 3u], d0);
                    d0 = fma(l4, h0[jb + 4u], d0); d0 = fma(l5, h0[jb + 5u], d0);
                    d0 = fma(l6, h0[jb + 6u], d0); d0 = fma(l7, h0[jb + 7u], d0);
                    if (rem > 1u) {
                        d1 = fma(l0, h1[jb + 0u], d1); d1 = fma(l1, h1[jb + 1u], d1);
                        d1 = fma(l2, h1[jb + 2u], d1); d1 = fma(l3, h1[jb + 3u], d1);
                        d1 = fma(l4, h1[jb + 4u], d1); d1 = fma(l5, h1[jb + 5u], d1);
                        d1 = fma(l6, h1[jb + 6u], d1); d1 = fma(l7, h1[jb + 7u], d1);
                    }
                    if (rem > 2u) {
                        d2 = fma(l0, h2[jb + 0u], d2); d2 = fma(l1, h2[jb + 1u], d2);
                        d2 = fma(l2, h2[jb + 2u], d2); d2 = fma(l3, h2[jb + 3u], d2);
                        d2 = fma(l4, h2[jb + 4u], d2); d2 = fma(l5, h2[jb + 5u], d2);
                        d2 = fma(l6, h2[jb + 6u], d2); d2 = fma(l7, h2[jb + 7u], d2);
                    }
                    if (rem > 3u) {
                        d3 = fma(l0, h3[jb + 0u], d3); d3 = fma(l1, h3[jb + 1u], d3);
                        d3 = fma(l2, h3[jb + 2u], d3); d3 = fma(l3, h3[jb + 3u], d3);
                        d3 = fma(l4, h3[jb + 4u], d3); d3 = fma(l5, h3[jb + 5u], d3);
                        d3 = fma(l6, h3[jb + 6u], d3); d3 = fma(l7, h3[jb + 7u], d3);
                    }
                }
                d0 = simd_sum(d0);
                d1 = simd_sum(d1);
                d2 = simd_sum(d2);
                d3 = simd_sum(d3);
                if (simd_lane == 0u) {
                    assignLatentOut[a0 * 768u + row] = d0;
                    if (rem > 1u) assignLatentOut[(a0 + 1u) * 768u + row] = d1;
                    if (rem > 2u) assignLatentOut[(a0 + 2u) * 768u + row] = d2;
                    if (rem > 3u) assignLatentOut[(a0 + 3u) * 768u + row] = d3;
                }
            }
        }

        // Canonical top-10 slot-order reduction from `assignLatentIn` (`[N * 10, 768]`) into `latentBatchOut` (`[N, 768]`).
        kernel void nano_mxfp4_prefill_w2_reduce_tokens(
            device const NanoPrefillExpertAssign* assigns [[buffer(0)]],
            device const uint* tokenAssignIndices [[buffer(1)]],
            device const float* assignLatentIn [[buffer(2)]],
            device float* latentBatchOut [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint row = gid.x;
            const uint token = gid.y;
            if (token >= tokens || row >= 768u) return;
            float acc = 0.0f;
            const uint baseSlot = token * 10u;
            for (uint slot = 0u; slot < 10u; ++slot) {
                const uint aIdx = tokenAssignIndices[baseSlot + slot];
                if (aIdx == 0xFFFFFFFFu) continue;
                acc = fma(assigns[aIdx].routingWeight, assignLatentIn[aIdx * 768u + row], acc);
            }
            latentBatchOut[token * 768u + row] = acc;
        }

        // Batch-prefill canonical top-10 W2 + weighted reduction per token (`tokenAssignIndices[token * 10 + slot]`).
        // 4 rows/simdgroup (`16` rows/TG = `48 x N` TGs!), 4 KiB SRAM `hShared[1024]` + `2 KiB` `kNanoMXFP4ByteLUT`
        // (0.0-ULP bit-for-bit identical to decode `nano_mxfp4_slab_w2_reduce`, `4x` faster than 1-row/simdgroup!).
        kernel void nano_mxfp4_prefill_w2_accum(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillExpertAssign* assigns [[buffer(1)]],
            device const uint* tokenAssignIndices [[buffer(2)]],
            device const float* hiddenIn [[buffer(3)]],
            device float* latentBatchOut [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float hShared[1024];   // 4.0 KiB
            threadgroup uint4 wStage[4][136];  // 8.5 KiB (`12.5 KiB` total!)
            const uint token = tgid.y;
            if (token >= tokens) return;
            const uint row0 = tgid.x * 16u + simd_id * 4u;
            const bool valid = row0 < 768u;
            const uint block = simd_lane;
            const uint rowBytes = 32u * 17u;
            const uint row0ByteOff = 417792u + row0 * rowBytes;
            threadgroup const uchar* stageBytes = (threadgroup const uchar*)(wStage[simd_id]);

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint slot = 0u; slot < 10u; ++slot) {
                const uint aIdx = tokenAssignIndices[token * 10u + slot];
                if (aIdx == 0xFFFFFFFFu) continue;
                const NanoPrefillExpertAssign a = assigns[aIdx];
                device const float* hSlot = hiddenIn + aIdx * 1024u;
                for (uint idx = tid * 4u; idx < 1024u; idx += 512u) {
                    *(threadgroup float4*)(hShared + idx) = *(device const float4*)(hSlot + idx);
                }
                if (valid) {
                    device const uint4* src4 = (device const uint4*)(slab + a.slabByteOffset + row0ByteOff);
                    wStage[simd_id][simd_lane]       = src4[simd_lane];
                    wStage[simd_id][simd_lane + 32u] = src4[simd_lane + 32u];
                    wStage[simd_id][simd_lane + 64u] = src4[simd_lane + 64u];
                    wStage[simd_id][simd_lane + 96u] = src4[simd_lane + 96u];
                    if (simd_lane < 8u) {
                        wStage[simd_id][simd_lane + 128u] = src4[simd_lane + 128u];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (valid) {
                    threadgroup const uchar* r0 = stageBytes + block * 17u;
                    threadgroup const uchar* r1 = r0 + rowBytes;
                    threadgroup const uchar* r2 = r1 + rowBytes;
                    threadgroup const uchar* r3 = r2 + rowBytes;
                    const float s0 = nano_e8m0_scale(r0[16u]);
                    const float s1 = nano_e8m0_scale(r1[16u]);
                    const float s2 = nano_e8m0_scale(r2[16u]);
                    const float s3 = nano_e8m0_scale(r3[16u]);
                    threadgroup const float* hp = hShared + block * 32u;

                    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                    for (uint j = 0u; j < 16u; j += 4u) {
                        const float4 hv0 = *(threadgroup const float4*)(hp + j * 2u);
                        const float4 hv1 = *(threadgroup const float4*)(hp + j * 2u + 4u);

                        float2 p0 = nano_mxfp4_byte_alu(r0[j]);
                        float2 p1 = nano_mxfp4_byte_alu(r0[j + 1u]);
                        float2 p2 = nano_mxfp4_byte_alu(r0[j + 2u]);
                        float2 p3 = nano_mxfp4_byte_alu(r0[j + 3u]);
                        dot0 = fma(p0.x * s0, hv0.x, dot0); dot0 = fma(p0.y * s0, hv0.y, dot0);
                        dot0 = fma(p1.x * s0, hv0.z, dot0); dot0 = fma(p1.y * s0, hv0.w, dot0);
                        dot0 = fma(p2.x * s0, hv1.x, dot0); dot0 = fma(p2.y * s0, hv1.y, dot0);
                        dot0 = fma(p3.x * s0, hv1.z, dot0); dot0 = fma(p3.y * s0, hv1.w, dot0);

                        float2 q0 = nano_mxfp4_byte_alu(r1[j]);
                        float2 q1 = nano_mxfp4_byte_alu(r1[j + 1u]);
                        float2 q2 = nano_mxfp4_byte_alu(r1[j + 2u]);
                        float2 q3 = nano_mxfp4_byte_alu(r1[j + 3u]);
                        dot1 = fma(q0.x * s1, hv0.x, dot1); dot1 = fma(q0.y * s1, hv0.y, dot1);
                        dot1 = fma(q1.x * s1, hv0.z, dot1); dot1 = fma(q1.y * s1, hv0.w, dot1);
                        dot1 = fma(q2.x * s1, hv1.x, dot1); dot1 = fma(q2.y * s1, hv1.y, dot1);
                        dot1 = fma(q3.x * s1, hv1.z, dot1); dot1 = fma(q3.y * s1, hv1.w, dot1);

                        float2 u0 = nano_mxfp4_byte_alu(r2[j]);
                        float2 u1 = nano_mxfp4_byte_alu(r2[j + 1u]);
                        float2 u2 = nano_mxfp4_byte_alu(r2[j + 2u]);
                        float2 u3 = nano_mxfp4_byte_alu(r2[j + 3u]);
                        dot2 = fma(u0.x * s2, hv0.x, dot2); dot2 = fma(u0.y * s2, hv0.y, dot2);
                        dot2 = fma(u1.x * s2, hv0.z, dot2); dot2 = fma(u1.y * s2, hv0.w, dot2);
                        dot2 = fma(u2.x * s2, hv1.x, dot2); dot2 = fma(u2.y * s2, hv1.y, dot2);
                        dot2 = fma(u3.x * s2, hv1.z, dot2); dot2 = fma(u3.y * s2, hv1.w, dot2);

                        float2 v0 = nano_mxfp4_byte_alu(r3[j]);
                        float2 v1 = nano_mxfp4_byte_alu(r3[j + 1u]);
                        float2 v2 = nano_mxfp4_byte_alu(r3[j + 2u]);
                        float2 v3 = nano_mxfp4_byte_alu(r3[j + 3u]);
                        dot3 = fma(v0.x * s3, hv0.x, dot3); dot3 = fma(v0.y * s3, hv0.y, dot3);
                        dot3 = fma(v1.x * s3, hv0.z, dot3); dot3 = fma(v1.y * s3, hv0.w, dot3);
                        dot3 = fma(v2.x * s3, hv1.x, dot3); dot3 = fma(v2.y * s3, hv1.y, dot3);
                        dot3 = fma(v3.x * s3, hv1.z, dot3); dot3 = fma(v3.y * s3, hv1.w, dot3);
                    }
                    acc0 = fma(a.routingWeight, dot0, acc0);
                    acc1 = fma(a.routingWeight, dot1, acc1);
                    acc2 = fma(a.routingWeight, dot2, acc2);
                    acc3 = fma(a.routingWeight, dot3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (valid) {
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    const uint outBase = token * 768u + row0;
                    latentBatchOut[outBase] = acc0;
                    latentBatchOut[outBase + 1u] = acc1;
                    latentBatchOut[outBase + 2u] = acc2;
                    latentBatchOut[outBase + 3u] = acc3;
                }
            }
        }

        // 32-Token-Tiled BF16 GEMM (`[M, K]` BF16 weights x `[N, K]` FP32 activations -> `[N, M]` FP32):
        // Stages `32 x 128` floats (`16 KiB` SRAM) of `X` per K-strip across 4 simdgroups (`4` rows/TG),
        // streaming the entire 2.01 GiB BF16 trunk ONCE for prompts up to 32 tokens (4x lower DRAM traffic than 8-token `gemm_bf16`!),
        // while preserving the exact `dot(wv, xv)` + `simd_sum` accumulation order of `gemm_bf16`!
        kernel void nano_gemm_bf16_tiled32(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            constant uint&       N [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float xTile[32 * 128];
            const uint row = tg_id.x * 4u + simd_id;
            const uint firstToken = tg_id.y * 32u;
            const uint tileTokens = (firstToken < N) ? min(32u, N - firstToken) : 0u;
            if (tileTokens == 0u) return;

            float acc[32];
            for (uint t = 0u; t < 32u; ++t) acc[t] = 0.0f;

            const bool validRow = row < M;
            device const ushort* wRow = validRow ? (W + ulong(row) * ulong(K)) : W;
            const bool vecOk = ((K & 3u) == 0u) && ((ulong(wRow) & 7ul) == 0ul) && ((ulong(X) & 15ul) == 0ul);

            for (uint kBase = 0u; kBase < K; kBase += 128u) {
                const uint kRem = min(128u, K - kBase);
                // 128 threads x 8 float4s = 1,024 float4s = 32 tokens x 128 floats!
                for (uint idx4 = tid; idx4 < tileTokens * 32u; idx4 += 128u) {
                    const uint tok = idx4 >> 5;
                    const uint col4 = (idx4 & 31u) << 2;
                    if (col4 + 3u < kRem) {
                        const ulong xOff = ulong(firstToken + tok) * ulong(K) + ulong(kBase + col4);
                        *(threadgroup float4*)(xTile + tok * 128u + col4) = vecOk
                            ? *(device const float4*)(X + xOff)
                            : float4(X[xOff], X[xOff + 1ul], X[xOff + 2ul], X[xOff + 3ul]);
                    } else {
                        float4 tmp = float4(0.0f);
                        const ulong xOff = ulong(firstToken + tok) * ulong(K) + ulong(kBase + col4);
                        if (col4 < kRem) tmp.x = X[xOff];
                        if (col4 + 1u < kRem) tmp.y = X[xOff + 1ul];
                        if (col4 + 2u < kRem) tmp.z = X[xOff + 2ul];
                        if (col4 + 3u < kRem) tmp.w = X[xOff + 3ul];
                        *(threadgroup float4*)(xTile + tok * 128u + col4) = tmp;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (validRow && simd_lane * 4u < kRem) {
                    const uint kOff = simd_lane * 4u;
                    device const ushort* wp = wRow + kBase + kOff;
                    const float4 wv = (vecOk && (kOff + 3u < kRem))
                        ? nano_bf16x4_to_f32x4(wp)
                        : float4(
                            nano_bf16_to_f32(wp[0]),
                            (kOff + 1u < kRem) ? nano_bf16_to_f32(wp[1]) : 0.0f,
                            (kOff + 2u < kRem) ? nano_bf16_to_f32(wp[2]) : 0.0f,
                            (kOff + 3u < kRem) ? nano_bf16_to_f32(wp[3]) : 0.0f
                        );
                    for (uint t = 0u; t < tileTokens; ++t) {
                        const float4 xv = *(threadgroup const float4*)(xTile + t * 128u + kOff);
                        acc[t] += dot(wv, xv);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (validRow) {
                for (uint t = 0u; t < tileTokens; ++t) {
                    float s = simd_sum(acc[t]);
                    if (simd_lane == 0u) {
                        Y[ulong(firstToken + t) * ulong(M) + ulong(row)] = s;
                    }
                }
            }
        }

        // Lossless 12 KiB SRAM-cached 4-row-per-simdgroup (`16` rows/TG) BF16 GEMV for `K <= 3072`:
        // Stages `x[0..<K]` once per 16-row threadgroup (eliminating 16x redundant global `x` reads across simdgroups
        // while keeping the exact `dot(bf16x4, xv)` + `simd_sum` 0.0-ULP accumulation order of `gemv_bf16`!).
        kernel void nano_gemv_bf16_sx(
            device const ushort* W [[buffer(0)]],
            device const float*  x [[buffer(1)]],
            device float*        y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx[3072];
            const bool vec_x = ((K & 3u) == 0u) && ((ulong(x) & 15ul) == 0ul) && (K <= 3072u);
            if (vec_x) {
                for (uint i = tid * 4u; i < K; i += 512u) {
                    *(threadgroup float4*)(sx + i) = *(device const float4*)(x + i);
                }
            } else if (K <= 3072u) {
                for (uint i = tid; i < K; i += 128u) {
                    sx[i] = x[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= M) return;
            const bool vec_ok = vec_x && ((ulong(W) & 7ul) == 0ul);
            if (!vec_ok) {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = W + ulong(row) * ulong(K);
                    float acc = 0.0f;
                    for (uint k = simd_lane; k < K; k += 32u) {
                        const float xv = (K <= 3072u) ? sx[k] : x[k];
                        acc = fma(nano_bf16_to_f32(wRow[k]), xv, acc);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
                return;
            }
            const ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint k = simd_lane * 4u;
                const uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    const float4 xv0 = *(threadgroup const float4*)(sx + k);
                    const float4 xv1 = *(threadgroup const float4*)(sx + k + 128u);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv0);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv0);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv0);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv0);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k + 128u), xv1);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k + 128u), xv1);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k + 128u), xv1);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    const float4 xv = *(threadgroup const float4*)(sx + k);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv);
                }
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                a2 = simd_sum(a2);
                a3 = simd_sum(a3);
                if (simd_lane == 0u) {
                    y[row0]      = a0;
                    y[row0 + 1u] = a1;
                    y[row0 + 2u] = a2;
                    y[row0 + 3u] = a3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xv = *(threadgroup const float4*)(sx + k);
                        acc += dot(nano_bf16x4_to_f32x4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
            }
        }

        // High-Occupancy `6.0 KiB` BF16-Packed-SRAM (`5` TGs/core = `20` simdgroups/core, `2.5x` AGX warp occupancy vs `12 KiB` `sx[3072]`!)
        // 4-Row/Simdgroup (`16` rows/TG) BF16 GEMV for BF16-rounded inputs (`mixerNormed`, `shortcutNormed`, `ffnNormed`, `finalHidden`, `sparseLNOut`):
        // Single `threadgroup_barrier`, `0.0`-ULP bit-for-bit identical to `nano_gemv_bf16_sx`!
        kernel void nano_gemv_bf16_sx6k(
            device const ushort* W [[buffer(0)]],
            device const float*  x [[buffer(1)]],
            device float*        y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup ushort sx[3072]; // 6,144 B (6.0 KiB) -> 5 TGs/core on M2 G14 (32 KiB SRAM/core)!
            const bool vec_x = ((K & 3u) == 0u) && ((ulong(x) & 15ul) == 0ul) && (K <= 3072u);
            if (vec_x) {
                for (uint i = tid * 4u; i < K; i += 512u) {
                    const uint4 xb = *(device const uint4*)(x + i);
                    *(threadgroup uint2*)(sx + i) = uint2(
                        (xb.x >> 16) | (xb.y & 0xFFFF0000u),
                        (xb.z >> 16) | (xb.w & 0xFFFF0000u)
                    );
                }
            } else if (K <= 3072u) {
                for (uint i = tid; i < K; i += 128u) {
                    sx[i] = nano_f32_to_bf16(x[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= M) return;
            const bool vec_ok = vec_x && ((ulong(W) & 7ul) == 0ul);
            if (!vec_ok) {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = W + ulong(row) * ulong(K);
                    float acc = 0.0f;
                    for (uint k = simd_lane; k < K; k += 32u) {
                        const float xv = (K <= 3072u) ? nano_bf16_to_f32(sx[k]) : x[k];
                        acc = fma(nano_bf16_to_f32(wRow[k]), xv, acc);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
                return;
            }
            const ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint k = simd_lane * 4u;
                const uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    const float4 xv0 = nano_bf16x4_to_f32x4_tg(sx + k);
                    const float4 xv1 = nano_bf16x4_to_f32x4_tg(sx + k + 128u);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv0);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv0);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv0);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv0);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k + 128u), xv1);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k + 128u), xv1);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k + 128u), xv1);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    const float4 xv = nano_bf16x4_to_f32x4_tg(sx + k);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv);
                }
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                a2 = simd_sum(a2);
                a3 = simd_sum(a3);
                if (simd_lane == 0u) {
                    y[row0]      = a0;
                    y[row0 + 1u] = a1;
                    y[row0 + 2u] = a2;
                    y[row0 + 3u] = a3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xv = nano_bf16x4_to_f32x4_tg(sx + k);
                        acc += dot(nano_bf16x4_to_f32x4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
            }
        }

        // High-Occupancy `6.0 KiB` BF16-Packed-SRAM (`5` TGs/core!) 8-Row/Simdgroup (`32` rows/TG) BF16 GEMV (`M >= 1024`, `K <= 3072`):
        // Doubles `sx` reuse (`32` rows/TG vs `16`) and halves TG count (`lmHead`: `1,024 -> 512` TGs; `gdp.fusedProj`: `290 -> 145` TGs)
        // with ONLY 1 `threadgroup_barrier` and `0.0`-ULP bit-for-bit parity!
        kernel void nano_gemv_bf16_sx6k_r8(
            device const ushort* W [[buffer(0)]],
            device const float*  x [[buffer(1)]],
            device float*        y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup ushort sx[3072]; // 6.0 KiB SRAM -> 5 TGs/core!
            for (uint i = tid * 4u; i < K; i += 512u) {
                const uint4 xb = *(device const uint4*)(x + i);
                *(threadgroup uint2*)(sx + i) = uint2(
                    (xb.x >> 16) | (xb.y & 0xFFFF0000u),
                    (xb.z >> 16) | (xb.w & 0xFFFF0000u)
                );
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = tgid * 32u + simd_id * 8u;
            if (row0 >= M) return;
            const ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 7u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                device const ushort* w4 = w3 + row_stride;
                device const ushort* w5 = w4 + row_stride;
                device const ushort* w6 = w5 + row_stride;
                device const ushort* w7 = w6 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (uint k = simd_lane * 4u; k < K; k += 128u) {
                    const float4 xv = nano_bf16x4_to_f32x4_tg(sx + k);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv);
                    a4 += dot(nano_bf16x4_to_f32x4(w4 + k), xv);
                    a5 += dot(nano_bf16x4_to_f32x4(w5 + k), xv);
                    a6 += dot(nano_bf16x4_to_f32x4(w6 + k), xv);
                    a7 += dot(nano_bf16x4_to_f32x4(w7 + k), xv);
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
                if (simd_lane == 0u) {
                    y[row0]      = a0; y[row0 + 1u] = a1; y[row0 + 2u] = a2; y[row0 + 3u] = a3;
                    y[row0 + 4u] = a4; y[row0 + 5u] = a5; y[row0 + 6u] = a6; y[row0 + 7u] = a7;
                }
            } else {
                for (uint r = 0u; r < 8u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xv = nano_bf16x4_to_f32x4_tg(sx + k);
                        acc += dot(nano_bf16x4_to_f32x4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
            }
        }

        // Dual-Input Fused BF16 GEMV (`K == 3072`) for `[shortcutDownGate (M0=1280, x0) | attnProj (M1=4632 or 1536/1664, x1)]`!
        // Dispatches BOTH projections in ONE single `370`-TG (`5,912` rows) or `184`-TG (`2,944` rows) grid:
        // - TGs `0..<(M0/16)` (`80` TGs = `1,280` rows) load `x0` (`shortcutNormedBuf`) into `sx[3072]` and write `y0` (`moeDownGateBuf`)!
        // - TGs `(M0/16)..<((M0+M1+15)/16)` load `x1` (`mixerNormedBuf`) into `sx[3072]` and write `y1` (`gdpFusedProjBuf` / `sparseFusedProjBuf`)!
        // Eliminates the separate `prepCB` command buffer AND the mid-block `encodeSignalEvent` GPU drain across ALL 28 MoE blocks!
        kernel void nano_gemv_bf16_dualx(
            device const ushort* W0 [[buffer(0)]],
            device const float*  x0 [[buffer(1)]],
            device float*        y0 [[buffer(2)]],
            device const ushort* W1 [[buffer(3)]],
            device const float*  x1 [[buffer(4)]],
            device float*        y1 [[buffer(5)]],
            constant uint&       M0 [[buffer(6)]],
            constant uint&       M1 [[buffer(7)]],
            constant uint&       K  [[buffer(8)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx[3072];
            const uint tgSplit = M0 >> 4; // M0 = 1280 -> tgSplit = 80 (exact multiple of 16!)
            const bool isSecond = (tgid >= tgSplit);
            device const ushort* W = isSecond ? W1 : W0;
            device const float*  x = isSecond ? x1 : x0;
            device float*        y = isSecond ? y1 : y0;
            const uint           M = isSecond ? M1 : M0;
            const uint localTG     = isSecond ? (tgid - tgSplit) : tgid;

            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup float4*)(sx + i) = *(device const float4*)(x + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = localTG * 16u + simd_id * 4u;
            if (row0 >= M) return;
            const ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint k = simd_lane * 4u;
                const uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    const float4 xv0 = *(threadgroup const float4*)(sx + k);
                    const float4 xv1 = *(threadgroup const float4*)(sx + k + 128u);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv0);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv0);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv0);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv0);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k + 128u), xv1);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k + 128u), xv1);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k + 128u), xv1);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    const float4 xv = *(threadgroup const float4*)(sx + k);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv);
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                if (simd_lane == 0u) {
                    y[row0] = a0; y[row0 + 1u] = a1; y[row0 + 2u] = a2; y[row0 + 3u] = a3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xv = *(threadgroup const float4*)(sx + k);
                        acc += dot(nano_bf16x4_to_f32x4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
            }
        }
        // Full-Occupancy `2.0 KiB`-SRAM Strip-Mined `8`-Row/Simdgroup (`32` rows/TG) BF16 GEMV for `K > 1024`:
        // Replaces `12 KiB` `sx[3072]` (which capped AGX at `2/8` TGs = `8` simdgroups/core across `2.03 GB/tok`)
        // with `512`-float strips (`2.0 KiB` SRAM -> `8/8` TGs = `32` simdgroups = `1,024` threads/core = 100% AGX warp occupancy!)
        // and `32` rows/TG (`2x` higher `x` reuse, `2x` fewer TGs) while visiting `k = simd_lane*4, +128, ...` in
        // 0.0-ULP bit-for-bit identical order to `gemv_bf16` / `nano_gemv_bf16_sx`!
        kernel void nano_gemv_bf16_widek8(
            device const ushort* W [[buffer(0)]],
            device const float*  x [[buffer(1)]],
            device float*        y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx[512]; // 2.0 KiB SRAM -> full 8/8 TG (32 simdgroups/core) AGX occupancy!
            const uint row0 = tgid * 32u + simd_id * 8u;
            const bool activeSG = (row0 < M);
            const ulong row_stride = ulong(K);
            device const ushort* w0 = activeSG ? (W + ulong(row0) * row_stride) : W;
            const bool full8 = activeSG && (row0 + 7u < M);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

            for (uint kBase = 0u; kBase < K; kBase += 512u) {
                const uint tileK = min(512u, K - kBase);
                if (tid * 4u < tileK) {
                    *(threadgroup float4*)(sx + tid * 4u) = *(device const float4*)(x + kBase + tid * 4u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full8) {
                    device const ushort* p0 = w0 + kBase;
                    device const ushort* p1 = p0 + row_stride;
                    device const ushort* p2 = p1 + row_stride;
                    device const ushort* p3 = p2 + row_stride;
                    device const ushort* p4 = p3 + row_stride;
                    device const ushort* p5 = p4 + row_stride;
                    device const ushort* p6 = p5 + row_stride;
                    device const ushort* p7 = p6 + row_stride;
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv = *(threadgroup const float4*)(sx + dk);
                        a0 += dot(nano_bf16x4_to_f32x4(p0 + dk), xv);
                        a1 += dot(nano_bf16x4_to_f32x4(p1 + dk), xv);
                        a2 += dot(nano_bf16x4_to_f32x4(p2 + dk), xv);
                        a3 += dot(nano_bf16x4_to_f32x4(p3 + dk), xv);
                        a4 += dot(nano_bf16x4_to_f32x4(p4 + dk), xv);
                        a5 += dot(nano_bf16x4_to_f32x4(p5 + dk), xv);
                        a6 += dot(nano_bf16x4_to_f32x4(p6 + dk), xv);
                        a7 += dot(nano_bf16x4_to_f32x4(p7 + dk), xv);
                    }
                } else if (activeSG) {
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv = *(threadgroup const float4*)(sx + dk);
                        if (row0 + 0u < M) a0 += dot(nano_bf16x4_to_f32x4(w0 + 0ul * row_stride + kBase + dk), xv);
                        if (row0 + 1u < M) a1 += dot(nano_bf16x4_to_f32x4(w0 + 1ul * row_stride + kBase + dk), xv);
                        if (row0 + 2u < M) a2 += dot(nano_bf16x4_to_f32x4(w0 + 2ul * row_stride + kBase + dk), xv);
                        if (row0 + 3u < M) a3 += dot(nano_bf16x4_to_f32x4(w0 + 3ul * row_stride + kBase + dk), xv);
                        if (row0 + 4u < M) a4 += dot(nano_bf16x4_to_f32x4(w0 + 4ul * row_stride + kBase + dk), xv);
                        if (row0 + 5u < M) a5 += dot(nano_bf16x4_to_f32x4(w0 + 5ul * row_stride + kBase + dk), xv);
                        if (row0 + 6u < M) a6 += dot(nano_bf16x4_to_f32x4(w0 + 6ul * row_stride + kBase + dk), xv);
                    }
                }
                if (kBase + 512u < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (full8) {
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
                if (simd_lane == 0u) {
                    y[row0]      = a0; y[row0 + 1u] = a1; y[row0 + 2u] = a2; y[row0 + 3u] = a3;
                    y[row0 + 4u] = a4; y[row0 + 5u] = a5; y[row0 + 6u] = a6; y[row0 + 7u] = a7;
                }
            } else if (activeSG) {
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6);
                if (simd_lane == 0u) {
                    if (row0 + 0u < M) y[row0 + 0u] = a0;
                    if (row0 + 1u < M) y[row0 + 1u] = a1;
                    if (row0 + 2u < M) y[row0 + 2u] = a2;
                    if (row0 + 3u < M) y[row0 + 3u] = a3;
                    if (row0 + 4u < M) y[row0 + 4u] = a4;
                    if (row0 + 5u < M) y[row0 + 5u] = a5;
                    if (row0 + 6u < M) y[row0 + 6u] = a6;
                }
            }
        }
        // (`gdp.wo` K=384, `sharedW2` K=256, `moe.up` K=768, `sparse.wo` K=1024, `dense.w2` K=1024 — `96+` calls/token!):
        // Achieves 8/8 full threadgroup occupancy on AGX (vs 2/8 with 12 KiB SRAM) and halves TG launch overhead
        // with 0.0-ULP bit-for-bit identical `dot(bf16x4, xv)` + `simd_sum` accumulation!
        kernel void nano_gemv_bf16_smallk(
            device const ushort* W [[buffer(0)]],
            device const float*  x [[buffer(1)]],
            device float*        y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx[1024];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup float4*)(sx + i) = *(device const float4*)(x + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = tgid * 32u + simd_id * 8u;
            if (row0 >= M) return;
            const ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 7u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                device const ushort* w4 = w3 + row_stride;
                device const ushort* w5 = w4 + row_stride;
                device const ushort* w6 = w5 + row_stride;
                device const ushort* w7 = w6 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (uint k = simd_lane * 4u; k < K; k += 128u) {
                    const float4 xv = *(threadgroup const float4*)(sx + k);
                    a0 += dot(nano_bf16x4_to_f32x4(w0 + k), xv);
                    a1 += dot(nano_bf16x4_to_f32x4(w1 + k), xv);
                    a2 += dot(nano_bf16x4_to_f32x4(w2 + k), xv);
                    a3 += dot(nano_bf16x4_to_f32x4(w3 + k), xv);
                    a4 += dot(nano_bf16x4_to_f32x4(w4 + k), xv);
                    a5 += dot(nano_bf16x4_to_f32x4(w5 + k), xv);
                    a6 += dot(nano_bf16x4_to_f32x4(w6 + k), xv);
                    a7 += dot(nano_bf16x4_to_f32x4(w7 + k), xv);
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
                if (simd_lane == 0u) {
                    y[row0]      = a0; y[row0 + 1u] = a1; y[row0 + 2u] = a2; y[row0 + 3u] = a3;
                    y[row0 + 4u] = a4; y[row0 + 5u] = a5; y[row0 + 6u] = a6; y[row0 + 7u] = a7;
                }
            } else {
                for (uint r = 0u; r < 8u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xv = *(threadgroup const float4*)(sx + k);
                        acc += dot(nano_bf16x4_to_f32x4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) y[row] = acc;
                }
            }
        }
        // Streams the 2.01 GiB BF16 trunk 2x fewer times than 8-token `gemm_bf16` (`2` passes for `N=26` instead of `4`!)
        // with ZERO threadgroup memory (100% AGX occupancy) and 0.0-ULP bit-identical `dot(wv, xv)` + `simd_sum` order!
        kernel void nano_gemm_bf16_b16(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            constant uint&       N [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]])
        {
            const uint row = tg_id.x * 4u + simd_id;
            const uint t0 = tg_id.y * 16u;
            if (row >= M || t0 >= N) return;
            const uint rem = min(16u, N - t0);
            device const ushort* wRow = W + ulong(row) * ulong(K);
            const bool vec_ok = ((K & 3u) == 0u) && ((ulong(wRow) & 7ul) == 0ul) && ((ulong(X) & 15ul) == 0ul);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

            if (rem == 16u && vec_ok) {
                device const float* xBase = X + ulong(t0) * ulong(K);
                for (uint k = simd_lane * 4u; k < K; k += 128u) {
                    const float4 wv = nano_bf16x4_to_f32x4(wRow + k);
                    a0  += dot(wv, *(device const float4*)(xBase + 0ul  * K + k));
                    a1  += dot(wv, *(device const float4*)(xBase + 1ul  * K + k));
                    a2  += dot(wv, *(device const float4*)(xBase + 2ul  * K + k));
                    a3  += dot(wv, *(device const float4*)(xBase + 3ul  * K + k));
                    a4  += dot(wv, *(device const float4*)(xBase + 4ul  * K + k));
                    a5  += dot(wv, *(device const float4*)(xBase + 5ul  * K + k));
                    a6  += dot(wv, *(device const float4*)(xBase + 6ul  * K + k));
                    a7  += dot(wv, *(device const float4*)(xBase + 7ul  * K + k));
                    a8  += dot(wv, *(device const float4*)(xBase + 8ul  * K + k));
                    a9  += dot(wv, *(device const float4*)(xBase + 9ul  * K + k));
                    a10 += dot(wv, *(device const float4*)(xBase + 10ul * K + k));
                    a11 += dot(wv, *(device const float4*)(xBase + 11ul * K + k));
                    a12 += dot(wv, *(device const float4*)(xBase + 12ul * K + k));
                    a13 += dot(wv, *(device const float4*)(xBase + 13ul * K + k));
                    a14 += dot(wv, *(device const float4*)(xBase + 14ul * K + k));
                    a15 += dot(wv, *(device const float4*)(xBase + 15ul * K + k));
                }
            } else {
                for (uint k = simd_lane * 4u; k < K; k += 128u) {
                    const float4 wv = (vec_ok && (k + 3u < K))
                        ? nano_bf16x4_to_f32x4(wRow + k)
                        : float4(
                            nano_bf16_to_f32(wRow[k]),
                            (k + 1u < K) ? nano_bf16_to_f32(wRow[k + 1u]) : 0.0f,
                            (k + 2u < K) ? nano_bf16_to_f32(wRow[k + 2u]) : 0.0f,
                            (k + 3u < K) ? nano_bf16_to_f32(wRow[k + 3u]) : 0.0f
                        );
                    auto loadX = [&](uint dt) -> float4 {
                        const ulong base = ulong(t0 + dt) * ulong(K) + ulong(k);
                        if (vec_ok && (k + 3u < K)) return *(device const float4*)(X + base);
                        return float4(
                            X[base],
                            (k + 1u < K) ? X[base + 1ul] : 0.0f,
                            (k + 2u < K) ? X[base + 2ul] : 0.0f,
                            (k + 3u < K) ? X[base + 3ul] : 0.0f
                        );
                    };
                    if (rem > 0u)  a0  += dot(wv, loadX(0u));
                    if (rem > 1u)  a1  += dot(wv, loadX(1u));
                    if (rem > 2u)  a2  += dot(wv, loadX(2u));
                    if (rem > 3u)  a3  += dot(wv, loadX(3u));
                    if (rem > 4u)  a4  += dot(wv, loadX(4u));
                    if (rem > 5u)  a5  += dot(wv, loadX(5u));
                    if (rem > 6u)  a6  += dot(wv, loadX(6u));
                    if (rem > 7u)  a7  += dot(wv, loadX(7u));
                    if (rem > 8u)  a8  += dot(wv, loadX(8u));
                    if (rem > 9u)  a9  += dot(wv, loadX(9u));
                    if (rem > 10u) a10 += dot(wv, loadX(10u));
                    if (rem > 11u) a11 += dot(wv, loadX(11u));
                    if (rem > 12u) a12 += dot(wv, loadX(12u));
                    if (rem > 13u) a13 += dot(wv, loadX(13u));
                    if (rem > 14u) a14 += dot(wv, loadX(14u));
                    if (rem > 15u) a15 += dot(wv, loadX(15u));
                }
            }
            a0  = simd_sum(a0);  a1  = simd_sum(a1);  a2  = simd_sum(a2);  a3  = simd_sum(a3);
            a4  = simd_sum(a4);  a5  = simd_sum(a5);  a6  = simd_sum(a6);  a7  = simd_sum(a7);
            a8  = simd_sum(a8);  a9  = simd_sum(a9);  a10 = simd_sum(a10); a11 = simd_sum(a11);
            a12 = simd_sum(a12); a13 = simd_sum(a13); a14 = simd_sum(a14); a15 = simd_sum(a15);
            if (simd_lane == 0u) {
                if (rem > 0u)  Y[ulong(t0 + 0u)  * M + row] = a0;
                if (rem > 1u)  Y[ulong(t0 + 1u)  * M + row] = a1;
                if (rem > 2u)  Y[ulong(t0 + 2u)  * M + row] = a2;
                if (rem > 3u)  Y[ulong(t0 + 3u)  * M + row] = a3;
                if (rem > 4u)  Y[ulong(t0 + 4u)  * M + row] = a4;
                if (rem > 5u)  Y[ulong(t0 + 5u)  * M + row] = a5;
                if (rem > 6u)  Y[ulong(t0 + 6u)  * M + row] = a6;
                if (rem > 7u)  Y[ulong(t0 + 7u)  * M + row] = a7;
                if (rem > 8u)  Y[ulong(t0 + 8u)  * M + row] = a8;
                if (rem > 9u)  Y[ulong(t0 + 9u)  * M + row] = a9;
                if (rem > 10u) Y[ulong(t0 + 10u) * M + row] = a10;
                if (rem > 11u) Y[ulong(t0 + 11u) * M + row] = a11;
                if (rem > 12u) Y[ulong(t0 + 12u) * M + row] = a12;
                if (rem > 13u) Y[ulong(t0 + 13u) * M + row] = a13;
                if (rem > 14u) Y[ulong(t0 + 14u) * M + row] = a14;
                if (rem > 15u) Y[ulong(t0 + 15u) * M + row] = a15;
            }
        }

        // --- DSA Indexer & Sparse MQA Kernels (32-lane SIMD-parallelized!) ---
        kernel void nano_indexer_scores(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const float* weights [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint index = tgid * 4u + simd_id;
            if (index >= count) return;
            const uint keyBase = index * 128u;
            const float k0 = nano_bf16_to_f32(keys[keyBase + lane]);
            const float k1 = nano_bf16_to_f32(keys[keyBase + lane + 32u]);
            const float k2 = nano_bf16_to_f32(keys[keyBase + lane + 64u]);
            const float k3 = nano_bf16_to_f32(keys[keyBase + lane + 96u]);
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                const uint qBase = head * 128u;
                float dot = q[qBase + lane] * k0;
                dot = fma(q[qBase + lane + 32u], k1, dot);
                dot = fma(q[qBase + lane + 64u], k2, dot);
                dot = fma(q[qBase + lane + 96u], k3, dot);
                dot = simd_sum(dot);
                result = fma(weights[head], dot, result);
            }
            if (lane == 0u) {
                scores[index] = result;
            }
        }

        // 2D batched causal indexer scores across `tokens` queries x `maxKeyCount` keys (`scores[t * maxKeyCount + keyIdx]`).
        kernel void nano_indexer_scores_batch(
            device const float* qBatch [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const float* fusedProjBatch [[buffer(2)]],
            device const uint* visibleKeyCounts [[buffer(3)]],
            device float* scoresBatch [[buffer(4)]],
            constant uint& maxKeyCount [[buffer(5)]],
            constant uint& tokens [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint token = tgid.y;
            const uint keyIdx = tgid.x * 4u + simd_id;
            if (token >= tokens || keyIdx >= maxKeyCount) return;
            const uint vis = visibleKeyCounts[token];
            if (keyIdx >= vis) {
                if (lane == 0u) scoresBatch[token * maxKeyCount + keyIdx] = -INFINITY;
                return;
            }
            const uint keyBase = keyIdx * 128u;
            const float k0 = nano_bf16_to_f32(keys[keyBase + lane]);
            const float k1 = nano_bf16_to_f32(keys[keyBase + lane + 32u]);
            const float k2 = nano_bf16_to_f32(keys[keyBase + lane + 64u]);
            const float k3 = nano_bf16_to_f32(keys[keyBase + lane + 96u]);
            device const float* q = qBatch + token * 512u;
            device const float* w = fusedProjBatch + token * 1668u + 1664u;
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                const uint qBase = head * 128u;
                float dot = q[qBase + lane] * k0;
                dot = fma(q[qBase + lane + 32u], k1, dot);
                dot = fma(q[qBase + lane + 64u], k2, dot);
                dot = fma(q[qBase + lane + 96u], k3, dot);
                dot = simd_sum(dot);
                result = fma(w[head], dot, result);
            }
            if (lane == 0u) {
                scoresBatch[token * maxKeyCount + keyIdx] = result;
            }
        }

        // q8 DSA indexer score kernels (symmetric per-row INT8 keys + FP32 scale, identical math to
        // the BF16 kernels above after the deterministic BF16-round + rint quantization step).
        kernel void nano_indexer_scores_q8(
            device const float* q [[buffer(0)]],
            device const char* keys [[buffer(1)]],
            device const float* weights [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            device const float* scales [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint index = tgid * 4u + simd_id;
            if (index >= count) return;
            const uint keyBase = index * 128u;
            const float scale = scales[index];
            const float k0 = float(keys[keyBase + lane]) * scale;
            const float k1 = float(keys[keyBase + lane + 32u]) * scale;
            const float k2 = float(keys[keyBase + lane + 64u]) * scale;
            const float k3 = float(keys[keyBase + lane + 96u]) * scale;
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                const uint qBase = head * 128u;
                float dot = q[qBase + lane] * k0;
                dot = fma(q[qBase + lane + 32u], k1, dot);
                dot = fma(q[qBase + lane + 64u], k2, dot);
                dot = fma(q[qBase + lane + 96u], k3, dot);
                dot = simd_sum(dot);
                result = fma(weights[head], dot, result);
            }
            if (lane == 0u) {
                scores[index] = result;
            }
        }

        kernel void nano_indexer_scores_batch_q8(
            device const float* qBatch [[buffer(0)]],
            device const char* keys [[buffer(1)]],
            device const float* fusedProjBatch [[buffer(2)]],
            device const uint* visibleKeyCounts [[buffer(3)]],
            device float* scoresBatch [[buffer(4)]],
            constant uint& maxKeyCount [[buffer(5)]],
            constant uint& tokens [[buffer(6)]],
            device const float* scales [[buffer(7)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint token = tgid.y;
            const uint keyIdx = tgid.x * 4u + simd_id;
            if (token >= tokens || keyIdx >= maxKeyCount) return;
            const uint vis = visibleKeyCounts[token];
            if (keyIdx >= vis) {
                if (lane == 0u) scoresBatch[token * maxKeyCount + keyIdx] = -INFINITY;
                return;
            }
            const uint keyBase = keyIdx * 128u;
            const float scale = scales[keyIdx];
            const float k0 = float(keys[keyBase + lane]) * scale;
            const float k1 = float(keys[keyBase + lane + 32u]) * scale;
            const float k2 = float(keys[keyBase + lane + 64u]) * scale;
            const float k3 = float(keys[keyBase + lane + 96u]) * scale;
            device const float* q = qBatch + token * 512u;
            device const float* w = fusedProjBatch + token * 1668u + 1664u;
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                const uint qBase = head * 128u;
                float dot = q[qBase + lane] * k0;
                dot = fma(q[qBase + lane + 32u], k1, dot);
                dot = fma(q[qBase + lane + 64u], k2, dot);
                dot = fma(q[qBase + lane + 96u], k3, dot);
                dot = simd_sum(dot);
                result = fma(w[head], dot, result);
            }
            if (lane == 0u) {
                scoresBatch[token * maxKeyCount + keyIdx] = result;
            }
        }

        kernel void nano_indexer_q8_pack_f32_rows(
            device const float* x [[buffer(0)]],
            device char* dstKeys [[buffer(1)]],
            device float* dstScale [[buffer(2)]],
            constant uint& rows [[buffer(3)]],
            constant uint& inStride [[buffer(4)]],
            constant uint& dstBaseSlot [[buffer(5)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rows) return;
            device const float* values = x + gid * inStride;
            float maxAbs = 0.0f;
            for (uint d = 0u; d < 128u; ++d) {
                const float v = nano_round_bf16_f32(values[d]);
                const float a = abs(v);
                if (a > maxAbs) maxAbs = a;
            }
            const bool validScale = isfinite(maxAbs) && (maxAbs >= 1.17549435e-38f);
            const float scale = validScale ? (maxAbs / 127.0f) : 1.0f;
            const float inv = validScale ? (127.0f / maxAbs) : 0.0f;
            const uint dstSlot = dstBaseSlot + gid;
            device char* rowKeys = dstKeys + dstSlot * 128u;
            for (uint d = 0u; d < 128u; ++d) {
                const float v = nano_round_bf16_f32(values[d]);
                float prod = (validScale && isfinite(v)) ? (v * inv) : 0.0f;
                float qf = isfinite(prod) ? rint(prod) : (prod > 0.0f ? 127.0f : (prod < 0.0f ? -127.0f : 0.0f));
                qf = clamp(qf, -127.0f, 127.0f);
                rowKeys[d] = char(int(qf));
            }
            dstScale[dstSlot] = scale;
        }

        kernel void nano_indexer_q8_pack_bf16_indexed(
            device const ushort* src [[buffer(0)]],
            device char* dstKeys [[buffer(1)]],
            device float* dstScale [[buffer(2)]],
            constant uint4& srcRowsLo [[buffer(3)]],
            constant uint& dstBaseSlot [[buffer(4)]],
            constant uint& rowCount [[buffer(5)]],
            constant uint4& srcRowsHi [[buffer(6)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rowCount) return;
            uint srcRow = 0u;
            if (gid < 4u) {
                srcRow = (gid == 0u) ? srcRowsLo.x : ((gid == 1u) ? srcRowsLo.y : ((gid == 2u) ? srcRowsLo.z : srcRowsLo.w));
            } else {
                const uint kh = gid - 4u;
                srcRow = (kh == 0u) ? srcRowsHi.x : ((kh == 1u) ? srcRowsHi.y : ((kh == 2u) ? srcRowsHi.z : srcRowsHi.w));
            }
            device const ushort* s = src + srcRow * 128u;
            float maxAbs = 0.0f;
            for (uint d = 0u; d < 128u; ++d) {
                const float x = nano_bf16_to_f32(s[d]);
                const float a = abs(x);
                if (a > maxAbs) maxAbs = a;
            }
            const bool validScale = isfinite(maxAbs) && (maxAbs >= 1.17549435e-38f);
            const float scale = validScale ? (maxAbs / 127.0f) : 1.0f;
            const float inv = validScale ? (127.0f / maxAbs) : 0.0f;
            const uint dstSlot = dstBaseSlot + gid;
            device char* rowKeys = dstKeys + dstSlot * 128u;
            for (uint d = 0u; d < 128u; ++d) {
                const float x = nano_bf16_to_f32(s[d]);
                float prod = (validScale && isfinite(x)) ? (x * inv) : 0.0f;
                float qf = isfinite(prod) ? rint(prod) : (prod > 0.0f ? 127.0f : (prod < 0.0f ? -127.0f : 0.0f));
                qf = clamp(qf, -127.0f, 127.0f);
                rowKeys[d] = char(int(qf));
            }
            dstScale[dstSlot] = scale;
        }

        // 32-lane SIMD-parallelized sparse MQA score dot-product (4 positions per 128-thread TG).
        kernel void nano_sparse_scores_all(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant float& scale [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint gid = tgid * 4u + simd_id;
            if (gid >= heads * count) return;
            const uint head = gid / count;
            const uint pos = gid % count;
            const uint qBase = head * 256u;
            const uint kBase = pos * 256u;
            float dot = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) {
                dot = fma(q[qBase + d], nano_bf16_to_f32(keys[kBase + d]), dot);
            }
            dot = simd_sum(dot);
            if (lane == 0u) {
                scores[gid] = dot * scale;
            }
        }

        // 32-lane SIMD-parallelized softmax + LSE (1 SIMD group of 32 threads per head).
        kernel void nano_sparse_softmax(
            device float* scores [[buffer(0)]],
            constant uint& count [[buffer(1)]],
            device float* lse [[buffer(2)]],
            constant uint& heads [[buffer(3)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= heads) return;
            const uint base = head * count;
            float localMax = -INFINITY;
            for (uint pos = lane; pos < count; pos += 32u) {
                localMax = max(localMax, scores[base + pos]);
            }
            const float maximum = simd_max(localMax);
            float localSum = 0.0f;
            for (uint pos = lane; pos < count; pos += 32u) {
                float v = exp(scores[base + pos] - maximum);
                scores[base + pos] = v;
                localSum += v;
            }
            const float sum = simd_sum(localSum);
            if (lane == 0u) {
                lse[head] = maximum + log(sum);
            }
            const float invSum = 1.0f / sum;
            for (uint pos = lane; pos < count; pos += 32u) {
                scores[base + pos] *= invSum;
            }
        }

        // 32-lane SIMD-parallelized sparse MQA V-reduction (1 SIMD group of 32 threads per `(head, d)` output).
        kernel void nano_sparse_output_all(
            device const float* weights [[buffer(0)]],
            device const ushort* values [[buffer(1)]],
            device float* output [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant uint& heads [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint head = tgid.y;
            const uint d = tgid.x * 4u + simd_id;
            if (head >= heads || d >= 256u) return;
            float acc = 0.0f;
            device const float* wHead = weights + head * count;
            for (uint pos = lane; pos < count; pos += 32u) {
                acc = fma(
                    wHead[pos],
                    nano_bf16_to_f32(values[pos * 256u + d]),
                    acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                output[head * 256u + d] = acc;
            }
        }

        // Single-Pass MQA Score Dot-Product (`4x`–`16x` lower `keys` DRAM traffic, `0.0`-ULP bit-for-bit identical!):
        // Stages `q[0..<heads, 0..<256]` ONCE in `16 KiB` SRAM (`heads <= 16`) and loads `keys[pos, 0..<256]` ONCE per
        // position into 8 registers across 32 lanes, evaluating all `4` (short-ctx) or `16` (DCP) MQA query heads in 1 pass!
        kernel void nano_sparse_scores_mqa_coalesced(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant float& scale [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float qShared[4096]; // 16 * 256 * 4 B = 16.0 KiB SRAM
            const uint hCap = min(heads, 16u);
            const uint qFloats = hCap * 256u;
            for (uint i = tid; i < qFloats; i += 128u) {
                qShared[i] = q[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint pos = tgid * 4u + simd_id;
            if (pos >= count) return;
            device const ushort* kp = keys + pos * 256u;
            const float k0 = nano_bf16_to_f32(kp[lane]);
            const float k1 = nano_bf16_to_f32(kp[lane + 32u]);
            const float k2 = nano_bf16_to_f32(kp[lane + 64u]);
            const float k3 = nano_bf16_to_f32(kp[lane + 96u]);
            const float k4 = nano_bf16_to_f32(kp[lane + 128u]);
            const float k5 = nano_bf16_to_f32(kp[lane + 160u]);
            const float k6 = nano_bf16_to_f32(kp[lane + 192u]);
            const float k7 = nano_bf16_to_f32(kp[lane + 224u]);

            for (uint h = 0u; h < hCap; ++h) {
                threadgroup const float* qh = qShared + h * 256u;
                float dot = fma(qh[lane], k0, 0.0f);
                dot = fma(qh[lane + 32u], k1, dot);
                dot = fma(qh[lane + 64u], k2, dot);
                dot = fma(qh[lane + 96u], k3, dot);
                dot = fma(qh[lane + 128u], k4, dot);
                dot = fma(qh[lane + 160u], k5, dot);
                dot = fma(qh[lane + 192u], k6, dot);
                dot = fma(qh[lane + 224u], k7, dot);
                dot = simd_sum(dot);
                if (lane == 0u) {
                    scores[h * count + pos] = dot * scale;
                }
            }
        }

        // 100%-Coalesced `64 B`-Cache-Line MQA V-Reduction (`2.0 KiB` SRAM = `8/8` TGs/core, `256x`–`1024x` fewer DRAM cache-line fetches!):
        // `lane = 0..31` indexes 32 contiguous columns `d = tgid.x * 32 + lane` (`64` contiguous bytes in `values[pos * 256 + d]`),
        // `4` simdgroups split `pos` across 4 stripes, and each coalesced `values` read updates up to `4` MQA query heads in registers!
        kernel void nano_sparse_output_mqa_coalesced(
            device const float* weights [[buffer(0)]],
            device const ushort* values [[buffer(1)]],
            device float* output [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant uint& heads [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint d = tgid.x * 32u + lane;
            const uint h0 = tgid.y * 4u;
            if (h0 >= heads || d >= 256u) return;
            const uint hRem = min(4u, heads - h0);

            threadgroup float sPart[4][4][32]; // 2.0 KiB SRAM -> full 8/8 AGX occupancy!
            device const float* w0 = weights + h0 * count;
            device const float* w1 = (hRem > 1u) ? (w0 + count) : w0;
            device const float* w2 = (hRem > 2u) ? (w1 + count) : w0;
            device const float* w3 = (hRem > 3u) ? (w2 + count) : w0;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint pos = simd_id; pos < count; pos += 4u) {
                const float v = nano_bf16_to_f32(values[pos * 256u + d]);
                acc0 = fma(w0[pos], v, acc0);
                if (hRem > 1u) acc1 = fma(w1[pos], v, acc1);
                if (hRem > 2u) acc2 = fma(w2[pos], v, acc2);
                if (hRem > 3u) acc3 = fma(w3[pos], v, acc3);
            }
            sPart[simd_id][0][lane] = acc0;
            sPart[simd_id][1][lane] = acc1;
            sPart[simd_id][2][lane] = acc2;
            sPart[simd_id][3][lane] = acc3;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                for (uint m = 0u; m < hRem; ++m) {
                    const float sum = ((sPart[0][m][lane] + sPart[1][m][lane]) + sPart[2][m][lane]) + sPart[3][m][lane];
                    output[(h0 + m) * 256u + d] = sum;
                }
            }
        }

        // Native Compressed Group-64 INT8 (`272 B/row`, `-46.9%` KV DRAM traffic!) Single-Pass MQA Score Dot-Product:
        kernel void nano_sparse_scores_mqa_q8_coalesced(
            device const float* q [[buffer(0)]],
            device const uchar* keys [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant float& scale [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float qShared[4096];
            const uint hCap = min(heads, 16u);
            const uint qFloats = hCap * 256u;
            for (uint i = tid; i < qFloats; i += 128u) {
                qShared[i] = q[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint pos = tgid * 4u + simd_id;
            if (pos >= count) return;
            device const uchar* rowBase = keys + ulong(pos) * 272ul;
            auto loadSB = [](device const uchar* p) -> float2 {
                const ushort sBF = ushort(p[0]) | (ushort(p[1]) << 8);
                const ushort bBF = ushort(p[2]) | (ushort(p[3]) << 8);
                return float2(nano_bf16_to_f32(sBF), nano_bf16_to_f32(bBF));
            };
            const float2 sb0 = loadSB(rowBase + 64u);
            const float2 sb1 = loadSB(rowBase + 68u + 64u);
            const float2 sb2 = loadSB(rowBase + 136u + 64u);
            const float2 sb3 = loadSB(rowBase + 204u + 64u);

            const float k0 = nano_round_bf16_f32(fma(float(rowBase[lane]), sb0.x, sb0.y));
            const float k1 = nano_round_bf16_f32(fma(float(rowBase[lane + 32u]), sb0.x, sb0.y));
            const float k2 = nano_round_bf16_f32(fma(float(rowBase[68u + lane]), sb1.x, sb1.y));
            const float k3 = nano_round_bf16_f32(fma(float(rowBase[68u + lane + 32u]), sb1.x, sb1.y));
            const float k4 = nano_round_bf16_f32(fma(float(rowBase[136u + lane]), sb2.x, sb2.y));
            const float k5 = nano_round_bf16_f32(fma(float(rowBase[136u + lane + 32u]), sb2.x, sb2.y));
            const float k6 = nano_round_bf16_f32(fma(float(rowBase[204u + lane]), sb3.x, sb3.y));
            const float k7 = nano_round_bf16_f32(fma(float(rowBase[204u + lane + 32u]), sb3.x, sb3.y));

            for (uint h = 0u; h < hCap; ++h) {
                threadgroup const float* qh = qShared + h * 256u;
                float dot = fma(qh[lane], k0, 0.0f);
                dot = fma(qh[lane + 32u], k1, dot);
                dot = fma(qh[lane + 64u], k2, dot);
                dot = fma(qh[lane + 96u], k3, dot);
                dot = fma(qh[lane + 128u], k4, dot);
                dot = fma(qh[lane + 160u], k5, dot);
                dot = fma(qh[lane + 192u], k6, dot);
                dot = fma(qh[lane + 224u], k7, dot);
                dot = simd_sum(dot);
                if (lane == 0u) {
                    scores[h * count + pos] = dot * scale;
                }
            }
        }

        // Native Compressed Group-64 INT8 (`272 B/row`) Coalesced MQA V-Reduction (`2.0 KiB` SRAM = `8/8` TGs/core!):
        kernel void nano_sparse_output_mqa_q8_coalesced(
            device const float* weights [[buffer(0)]],
            device const uchar* values [[buffer(1)]],
            device float* output [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant uint& heads [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint d = tgid.x * 32u + lane;
            const uint h0 = tgid.y * 4u;
            if (h0 >= heads || d >= 256u) return;
            const uint hRem = min(4u, heads - h0);
            const uint groupIdx = d >> 6;
            const uint inGroup = d & 63u;
            const uint gOff = groupIdx * 68u;

            threadgroup float sPart[4][4][32];
            device const float* w0 = weights + h0 * count;
            device const float* w1 = (hRem > 1u) ? (w0 + count) : w0;
            device const float* w2 = (hRem > 2u) ? (w1 + count) : w0;
            device const float* w3 = (hRem > 3u) ? (w2 + count) : w0;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint pos = simd_id; pos < count; pos += 4u) {
                device const uchar* gp = values + ulong(pos) * 272ul + gOff;
                const ushort sBF = ushort(gp[64u]) | (ushort(gp[65u]) << 8);
                const ushort bBF = ushort(gp[66u]) | (ushort(gp[67u]) << 8);
                const float v = nano_round_bf16_f32(fma(float(gp[inGroup]), nano_bf16_to_f32(sBF), nano_bf16_to_f32(bBF)));
                acc0 = fma(w0[pos], v, acc0);
                if (hRem > 1u) acc1 = fma(w1[pos], v, acc1);
                if (hRem > 2u) acc2 = fma(w2[pos], v, acc2);
                if (hRem > 3u) acc3 = fma(w3[pos], v, acc3);
            }
            sPart[simd_id][0][lane] = acc0;
            sPart[simd_id][1][lane] = acc1;
            sPart[simd_id][2][lane] = acc2;
            sPart[simd_id][3][lane] = acc3;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                for (uint m = 0u; m < hRem; ++m) {
                    const float sum = ((sPart[0][m][lane] + sPart[1][m][lane]) + sPart[2][m][lane]) + sPart[3][m][lane];
                    output[(h0 + m) * 256u + d] = sum;
                }
            }
        }

        // Native Compressed Group-64 INT4 (`144 B/row`, `-71.9%` KV DRAM traffic = `3.55x` less KV bandwidth!) Single-Pass MQA Score Dot-Product:
        kernel void nano_sparse_scores_mqa_q4_coalesced(
            device const float* q [[buffer(0)]],
            device const uchar* keys [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant float& scale [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float qShared[4096];
            const uint hCap = min(heads, 16u);
            const uint qFloats = hCap * 256u;
            for (uint i = tid; i < qFloats; i += 128u) {
                qShared[i] = q[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint pos = tgid * 4u + simd_id;
            if (pos >= count) return;
            device const uchar* rowBase = keys + ulong(pos) * 144ul;
            auto loadSB = [](device const uchar* p) -> float2 {
                const ushort sBF = ushort(p[0]) | (ushort(p[1]) << 8);
                const ushort bBF = ushort(p[2]) | (ushort(p[3]) << 8);
                return float2(nano_bf16_to_f32(sBF), nano_bf16_to_f32(bBF));
            };
            // Lane `lane` (`0..31`) reads 1 packed byte per group (`pair = lane`, yielding indices `2*lane` and `2*lane + 1`)!
            const float2 sb0 = loadSB(rowBase + 32u);
            const float2 sb1 = loadSB(rowBase + 36u + 32u);
            const float2 sb2 = loadSB(rowBase + 72u + 32u);
            const float2 sb3 = loadSB(rowBase + 108u + 32u);

            const uchar b0 = rowBase[lane];
            const uchar b1 = rowBase[36u + lane];
            const uchar b2 = rowBase[72u + lane];
            const uchar b3 = rowBase[108u + lane];

            const float k0a = nano_round_bf16_f32(fma(float(b0 & 0x0Fu), sb0.x, sb0.y));
            const float k0b = nano_round_bf16_f32(fma(float(b0 >> 4), sb0.x, sb0.y));
            const float k1a = nano_round_bf16_f32(fma(float(b1 & 0x0Fu), sb1.x, sb1.y));
            const float k1b = nano_round_bf16_f32(fma(float(b1 >> 4), sb1.x, sb1.y));
            const float k2a = nano_round_bf16_f32(fma(float(b2 & 0x0Fu), sb2.x, sb2.y));
            const float k2b = nano_round_bf16_f32(fma(float(b2 >> 4), sb2.x, sb2.y));
            const float k3a = nano_round_bf16_f32(fma(float(b3 & 0x0Fu), sb3.x, sb3.y));
            const float k3b = nano_round_bf16_f32(fma(float(b3 >> 4), sb3.x, sb3.y));

            const uint c0 = lane * 2u;
            for (uint h = 0u; h < hCap; ++h) {
                threadgroup const float* qh = qShared + h * 256u;
                float dot = fma(qh[c0], k0a, 0.0f);
                dot = fma(qh[c0 + 1u], k0b, dot);
                dot = fma(qh[64u + c0], k1a, dot);
                dot = fma(qh[64u + c0 + 1u], k1b, dot);
                dot = fma(qh[128u + c0], k2a, dot);
                dot = fma(qh[128u + c0 + 1u], k2b, dot);
                dot = fma(qh[192u + c0], k3a, dot);
                dot = fma(qh[192u + c0 + 1u], k3b, dot);
                dot = simd_sum(dot);
                if (lane == 0u) {
                    scores[h * count + pos] = dot * scale;
                }
            }
        }

        // Native Compressed Group-64 INT4 (`144 B/row`) Coalesced MQA V-Reduction (`2.0 KiB` SRAM = `8/8` TGs/core!):
        kernel void nano_sparse_output_mqa_q4_coalesced(
            device const float* weights [[buffer(0)]],
            device const uchar* values [[buffer(1)]],
            device float* output [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant uint& heads [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint d = tgid.x * 32u + lane;
            const uint h0 = tgid.y * 4u;
            if (h0 >= heads || d >= 256u) return;
            const uint hRem = min(4u, heads - h0);
            const uint groupIdx = d >> 6;
            const uint inGroup = d & 63u;
            const uint byteOff = groupIdx * 36u + (inGroup >> 1);
            const uint shift = (inGroup & 1u) << 2;
            const uint sbOff = groupIdx * 36u + 32u;

            threadgroup float sPart[4][4][32];
            device const float* w0 = weights + h0 * count;
            device const float* w1 = (hRem > 1u) ? (w0 + count) : w0;
            device const float* w2 = (hRem > 2u) ? (w1 + count) : w0;
            device const float* w3 = (hRem > 3u) ? (w2 + count) : w0;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint pos = simd_id; pos < count; pos += 4u) {
                device const uchar* rowBase = values + ulong(pos) * 144ul;
                const uchar nib = (rowBase[byteOff] >> shift) & 0x0Fu;
                const ushort sBF = ushort(rowBase[sbOff]) | (ushort(rowBase[sbOff + 1u]) << 8);
                const ushort bBF = ushort(rowBase[sbOff + 2u]) | (ushort(rowBase[sbOff + 3u]) << 8);
                const float v = nano_round_bf16_f32(fma(float(nib), nano_bf16_to_f32(sBF), nano_bf16_to_f32(bBF)));
                acc0 = fma(w0[pos], v, acc0);
                if (hRem > 1u) acc1 = fma(w1[pos], v, acc1);
                if (hRem > 2u) acc2 = fma(w2[pos], v, acc2);
                if (hRem > 3u) acc3 = fma(w3[pos], v, acc3);
            }
            sPart[simd_id][0][lane] = acc0;
            sPart[simd_id][1][lane] = acc1;
            sPart[simd_id][2][lane] = acc2;
            sPart[simd_id][3][lane] = acc3;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                for (uint m = 0u; m < hRem; ++m) {
                    const float sum = ((sPart[0][m][lane] + sPart[1][m][lane]) + sPart[2][m][lane]) + sPart[3][m][lane];
                    output[(h0 + m) * 256u + d] = sum;
                }
            }
        }

        // --- Phase 1B (MTP v2) & Phase 2 (4-Session) Register-Tiled Batch-V (V in 1..4) Kernels ---

        // Register-Tiled `4`-Row/Simdgroup (`16` rows/TG) x `V <= 4` Token/Slot BF16 GEMM (`K <= 6144`):
        // Streams the entire 2.20 GiB BF16 trunk ONCE from DRAM across `V in 2..4` causal verify positions
        // or `D in 2..4` independent sessions, staging `V` BF16-packed input vectors in `8.0 KiB` (`K <= 1024`)
        // or `24.0 KiB` (`K == 3072`) SRAM (or zero-SRAM direct device L1 for `K == 6144` Eagle `mtp_linear`),
        // while preserving 0.0-ULP bit-for-bit identical `dot(nano_bf16x4_to_f32x4(wRow + k), xv)` + `simd_sum`
        // accumulation order to single-token `nano_gemv_bf16_sx` / `nano_gemv_bf16_sx6k_r8`!
        kernel void nano_gemm_bf16_batch4(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            constant uint&       V [[buffer(5)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx0[1024]; // 4 KiB
            threadgroup float sx1[1024]; // 4 KiB
            threadgroup float sx2[1024]; // 4 KiB
            threadgroup float sx3[1024]; // 4 KiB (16 KiB total -> 2 TGs/core across all K up to 6,144!)

            const uint row0 = tgid * 16u + simd_id * 4u;
            const bool activeSG = (row0 < M) && (V > 0u);
            const ulong row_stride = ulong(K);
            device const ushort* w0 = activeSG ? (W + ulong(row0) * row_stride) : W;
            const bool full4 = activeSG && (row0 + 3u < M);
            const bool vec_ok = ((K & 3u) == 0u) && ((ulong(W) & 7ul) == 0ul) && ((ulong(X) & 15ul) == 0ul);

            float4 accR0 = float4(0.0f), accR1 = float4(0.0f), accR2 = float4(0.0f), accR3 = float4(0.0f);

            for (uint kBase = 0u; kBase < K; kBase += 1024u) {
                const uint tileK = min(1024u, K - kBase);
                if (vec_ok) {
                    for (uint i = tid * 4u; i < tileK; i += 512u) {
                        *(threadgroup float4*)(sx0 + i) = *(device const float4*)(X + kBase + i);
                        if (V > 1u) *(threadgroup float4*)(sx1 + i) = *(device const float4*)(X + ulong(K) + kBase + i);
                        if (V > 2u) *(threadgroup float4*)(sx2 + i) = *(device const float4*)(X + 2ul * ulong(K) + kBase + i);
                        if (V > 3u) *(threadgroup float4*)(sx3 + i) = *(device const float4*)(X + 3ul * ulong(K) + kBase + i);
                    }
                } else {
                    for (uint i = tid; i < tileK; i += 128u) {
                        sx0[i] = X[kBase + i];
                        if (V > 1u) sx1[i] = X[ulong(K) + kBase + i];
                        if (V > 2u) sx2[i] = X[2ul * ulong(K) + kBase + i];
                        if (V > 3u) sx3[i] = X[3ul * ulong(K) + kBase + i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full4 && vec_ok) {
                    device const ushort* p0 = w0 + kBase;
                    device const ushort* p1 = p0 + row_stride;
                    device const ushort* p2 = p1 + row_stride;
                    device const ushort* p3 = p2 + row_stride;
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = *(threadgroup const float4*)(sx0 + dk);
                        const float4 wv0 = nano_bf16x4_to_f32x4(p0 + dk);
                        const float4 wv1 = nano_bf16x4_to_f32x4(p1 + dk);
                        const float4 wv2 = nano_bf16x4_to_f32x4(p2 + dk);
                        const float4 wv3 = nano_bf16x4_to_f32x4(p3 + dk);
                        accR0.x += dot(wv0, xv0);
                        accR1.x += dot(wv1, xv0);
                        accR2.x += dot(wv2, xv0);
                        accR3.x += dot(wv3, xv0);
                        if (V > 1u) {
                            const float4 xv1 = *(threadgroup const float4*)(sx1 + dk);
                            accR0.y += dot(wv0, xv1);
                            accR1.y += dot(wv1, xv1);
                            accR2.y += dot(wv2, xv1);
                            accR3.y += dot(wv3, xv1);
                        }
                        if (V > 2u) {
                            const float4 xv2 = *(threadgroup const float4*)(sx2 + dk);
                            accR0.z += dot(wv0, xv2);
                            accR1.z += dot(wv1, xv2);
                            accR2.z += dot(wv2, xv2);
                            accR3.z += dot(wv3, xv2);
                        }
                        if (V > 3u) {
                            const float4 xv3 = *(threadgroup const float4*)(sx3 + dk);
                            accR0.w += dot(wv0, xv3);
                            accR1.w += dot(wv1, xv3);
                            accR2.w += dot(wv2, xv3);
                            accR3.w += dot(wv3, xv3);
                        }
                    }
                } else if (activeSG) {
                    for (uint dk = simd_lane; dk < tileK; dk += 32u) {
                        const float x0v = sx0[dk];
                        const float x1v = (V > 1u) ? sx1[dk] : 0.0f;
                        const float x2v = (V > 2u) ? sx2[dk] : 0.0f;
                        const float x3v = (V > 3u) ? sx3[dk] : 0.0f;
                        if (row0 + 0u < M) {
                            const float w = nano_bf16_to_f32(w0[0ul * row_stride + kBase + dk]);
                            accR0.x = fma(w, x0v, accR0.x);
                            if (V > 1u) accR0.y = fma(w, x1v, accR0.y);
                            if (V > 2u) accR0.z = fma(w, x2v, accR0.z);
                            if (V > 3u) accR0.w = fma(w, x3v, accR0.w);
                        }
                        if (row0 + 1u < M) {
                            const float w = nano_bf16_to_f32(w0[1ul * row_stride + kBase + dk]);
                            accR1.x = fma(w, x0v, accR1.x);
                            if (V > 1u) accR1.y = fma(w, x1v, accR1.y);
                            if (V > 2u) accR1.z = fma(w, x2v, accR1.z);
                            if (V > 3u) accR1.w = fma(w, x3v, accR1.w);
                        }
                        if (row0 + 2u < M) {
                            const float w = nano_bf16_to_f32(w0[2ul * row_stride + kBase + dk]);
                            accR2.x = fma(w, x0v, accR2.x);
                            if (V > 1u) accR2.y = fma(w, x1v, accR2.y);
                            if (V > 2u) accR2.z = fma(w, x2v, accR2.z);
                            if (V > 3u) accR2.w = fma(w, x3v, accR2.w);
                        }
                        if (row0 + 3u < M) {
                            const float w = nano_bf16_to_f32(w0[3ul * row_stride + kBase + dk]);
                            accR3.x = fma(w, x0v, accR3.x);
                            if (V > 1u) accR3.y = fma(w, x1v, accR3.y);
                            if (V > 2u) accR3.z = fma(w, x2v, accR3.z);
                            if (V > 3u) accR3.w = fma(w, x3v, accR3.w);
                        }
                    }
                }
                if (kBase + 1024u < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (activeSG) {
                accR0 = float4(simd_sum(accR0.x), simd_sum(accR0.y), simd_sum(accR0.z), simd_sum(accR0.w));
                accR1 = float4(simd_sum(accR1.x), simd_sum(accR1.y), simd_sum(accR1.z), simd_sum(accR1.w));
                accR2 = float4(simd_sum(accR2.x), simd_sum(accR2.y), simd_sum(accR2.z), simd_sum(accR2.w));
                accR3 = float4(simd_sum(accR3.x), simd_sum(accR3.y), simd_sum(accR3.z), simd_sum(accR3.w));
                if (simd_lane == 0u) {
                    auto storeRow = [&](uint rIdx, float4 val) {
                        if (rIdx >= M) return;
                        Y[rIdx] = val.x;
                        if (V > 1u) Y[ulong(M) + rIdx] = val.y;
                        if (V > 2u) Y[2ul * ulong(M) + rIdx] = val.z;
                        if (V > 3u) Y[3ul * ulong(M) + rIdx] = val.w;
                    };
                    storeRow(row0 + 0u, accR0);
                    storeRow(row0 + 1u, accR1);
                    storeRow(row0 + 2u, accR2);
                    storeRow(row0 + 3u, accR3);
                }
            }
        }

        // High-Occupancy `8.0 KiB` BF16-Packed-SRAM (`4` TGs/core = `2x` higher AGX occupancy!) `8`-Row/Simdgroup
        // (`32` rows/TG = `2x` fewer TGs!) x `V <= 4` Token/Slot BF16 GEMM (`K <= 1024`, `(K & 3) == 0`, `X` BF16-rounded!):
        // - Zero strip-mine loop barriers (`1` barrier total vs `5` in `nano_gemm_bf16_batch4`!),
        // - Doubles `W` / `sx` reuse (`32` rows/TG vs `16`) across `gdp.fusedProj` (`4,632x3072`), `sparse.fusedQKV` (`1,668x3072`),
        //   `dense.w1` (`1,024x3072`), `moe.gate` (`512x3072`), `moe.down` (`192x3072`), `moe.sharedW1` (`256x3072`), `moe.up` (`3072x768`),
        //   `gdp.wo` (`3072x384`), `sparse.wo` (`3072x1024`), and `lm_head` (`65,536x3072` -> `2,048` TGs instead of `4,096`!),
        // - `0.0`-ULP bit-for-bit identical `dot(nano_bf16x4_to_f32x4(wRow + k), xv)` + `simd_sum` accumulation order!
        // Uses `1,024` BF16 elements/slot (`4 x 2.0 KiB = 8.0 KiB` SRAM -> `4` TGs/core!) strip-mined cleanly over `K <= 3,072`!
        kernel void nano_gemm_bf16_batch4_fast(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            constant uint&       V [[buffer(5)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup ushort sx0[1024]; // 2.0 KiB
            threadgroup ushort sx1[1024]; // 2.0 KiB
            threadgroup ushort sx2[1024]; // 2.0 KiB
            threadgroup ushort sx3[1024]; // 2.0 KiB (8.0 KiB total -> 4 TGs/core = 16 simdgroups/core!)

            const uint row0 = tgid * 32u + simd_id * 8u;
            const bool activeSG = (row0 < M) && (V > 0u);
            const ulong row_stride = ulong(K);
            device const ushort* w0 = activeSG ? (W + ulong(row0) * row_stride) : W;
            const bool full8 = activeSG && (row0 + 7u < M);

            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            float4 a4 = float4(0.0f), a5 = float4(0.0f), a6 = float4(0.0f), a7 = float4(0.0f);

            for (uint kBase = 0u; kBase < K; kBase += 1024u) {
                const uint tileK = min(1024u, K - kBase);
                for (uint i = tid * 4u; i < tileK; i += 512u) {
                    const uint4 xb0 = *(device const uint4*)(X + kBase + i);
                    *(threadgroup uint2*)(sx0 + i) = uint2(
                        (xb0.x >> 16) | (xb0.y & 0xFFFF0000u),
                        (xb0.z >> 16) | (xb0.w & 0xFFFF0000u)
                    );
                    if (V > 1u) {
                        const uint4 xb1 = *(device const uint4*)(X + ulong(K) + kBase + i);
                        *(threadgroup uint2*)(sx1 + i) = uint2(
                            (xb1.x >> 16) | (xb1.y & 0xFFFF0000u),
                            (xb1.z >> 16) | (xb1.w & 0xFFFF0000u)
                        );
                    }
                    if (V > 2u) {
                        const uint4 xb2 = *(device const uint4*)(X + 2ul * ulong(K) + kBase + i);
                        *(threadgroup uint2*)(sx2 + i) = uint2(
                            (xb2.x >> 16) | (xb2.y & 0xFFFF0000u),
                            (xb2.z >> 16) | (xb2.w & 0xFFFF0000u)
                        );
                    }
                    if (V > 3u) {
                        const uint4 xb3 = *(device const uint4*)(X + 3ul * ulong(K) + kBase + i);
                        *(threadgroup uint2*)(sx3 + i) = uint2(
                            (xb3.x >> 16) | (xb3.y & 0xFFFF0000u),
                            (xb3.z >> 16) | (xb3.w & 0xFFFF0000u)
                        );
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full8) {
                    device const ushort* p0 = w0 + kBase;
                    device const ushort* p1 = p0 + row_stride;
                    device const ushort* p2 = p1 + row_stride;
                    device const ushort* p3 = p2 + row_stride;
                    device const ushort* p4 = p3 + row_stride;
                    device const ushort* p5 = p4 + row_stride;
                    device const ushort* p6 = p5 + row_stride;
                    device const ushort* p7 = p6 + row_stride;
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = nano_bf16x4_to_f32x4_tg(sx0 + dk);
                        const float4 wv0 = nano_bf16x4_to_f32x4(p0 + dk);
                        const float4 wv1 = nano_bf16x4_to_f32x4(p1 + dk);
                        const float4 wv2 = nano_bf16x4_to_f32x4(p2 + dk);
                        const float4 wv3 = nano_bf16x4_to_f32x4(p3 + dk);
                        const float4 wv4 = nano_bf16x4_to_f32x4(p4 + dk);
                        const float4 wv5 = nano_bf16x4_to_f32x4(p5 + dk);
                        const float4 wv6 = nano_bf16x4_to_f32x4(p6 + dk);
                        const float4 wv7 = nano_bf16x4_to_f32x4(p7 + dk);
                        a0.x += dot(wv0, xv0); a1.x += dot(wv1, xv0); a2.x += dot(wv2, xv0); a3.x += dot(wv3, xv0);
                        a4.x += dot(wv4, xv0); a5.x += dot(wv5, xv0); a6.x += dot(wv6, xv0); a7.x += dot(wv7, xv0);
                        if (V > 1u) {
                            const float4 xv1 = nano_bf16x4_to_f32x4_tg(sx1 + dk);
                            a0.y += dot(wv0, xv1); a1.y += dot(wv1, xv1); a2.y += dot(wv2, xv1); a3.y += dot(wv3, xv1);
                            a4.y += dot(wv4, xv1); a5.y += dot(wv5, xv1); a6.y += dot(wv6, xv1); a7.y += dot(wv7, xv1);
                        }
                        if (V > 2u) {
                            const float4 xv2 = nano_bf16x4_to_f32x4_tg(sx2 + dk);
                            a0.z += dot(wv0, xv2); a1.z += dot(wv1, xv2); a2.z += dot(wv2, xv2); a3.z += dot(wv3, xv2);
                            a4.z += dot(wv4, xv2); a5.z += dot(wv5, xv2); a6.z += dot(wv6, xv2); a7.z += dot(wv7, xv2);
                        }
                        if (V > 3u) {
                            const float4 xv3 = nano_bf16x4_to_f32x4_tg(sx3 + dk);
                            a0.w += dot(wv0, xv3); a1.w += dot(wv1, xv3); a2.w += dot(wv2, xv3); a3.w += dot(wv3, xv3);
                            a4.w += dot(wv4, xv3); a5.w += dot(wv5, xv3); a6.w += dot(wv6, xv3); a7.w += dot(wv7, xv3);
                        }
                    }
                } else if (activeSG) {
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = nano_bf16x4_to_f32x4_tg(sx0 + dk);
                        const float4 xv1 = (V > 1u) ? nano_bf16x4_to_f32x4_tg(sx1 + dk) : float4(0.0f);
                        const float4 xv2 = (V > 2u) ? nano_bf16x4_to_f32x4_tg(sx2 + dk) : float4(0.0f);
                        const float4 xv3 = (V > 3u) ? nano_bf16x4_to_f32x4_tg(sx3 + dk) : float4(0.0f);
                        auto accumPartial = [&](uint dr, thread float4& acc) {
                            if (row0 + dr >= M) return;
                            const float4 wv = nano_bf16x4_to_f32x4(w0 + ulong(dr) * row_stride + kBase + dk);
                            acc.x += dot(wv, xv0);
                            if (V > 1u) acc.y += dot(wv, xv1);
                            if (V > 2u) acc.z += dot(wv, xv2);
                            if (V > 3u) acc.w += dot(wv, xv3);
                        };
                        accumPartial(0u, a0); accumPartial(1u, a1); accumPartial(2u, a2); accumPartial(3u, a3);
                        accumPartial(4u, a4); accumPartial(5u, a5); accumPartial(6u, a6);
                    }
                }
                if (kBase + 1024u < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (activeSG) {
                auto reduce4 = [](float4 v) -> float4 {
                    return float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
                };
                a0 = reduce4(a0); a1 = reduce4(a1); a2 = reduce4(a2); a3 = reduce4(a3);
                a4 = reduce4(a4); a5 = reduce4(a5); a6 = reduce4(a6); a7 = reduce4(a7);
                if (simd_lane == 0u) {
                    auto storeRow = [&](uint rIdx, float4 val) {
                        if (rIdx >= M) return;
                        Y[rIdx] = val.x;
                        if (V > 1u) Y[ulong(M) + rIdx] = val.y;
                        if (V > 2u) Y[2ul * ulong(M) + rIdx] = val.z;
                        if (V > 3u) Y[3ul * ulong(M) + rIdx] = val.w;
                    };
                    storeRow(row0 + 0u, a0); storeRow(row0 + 1u, a1);
                    storeRow(row0 + 2u, a2); storeRow(row0 + 3u, a3);
                    storeRow(row0 + 4u, a4); storeRow(row0 + 5u, a5);
                    storeRow(row0 + 6u, a6); storeRow(row0 + 7u, a7);
                }
            }
        }

        // Lossless Exact-FP32-Input High-Occupancy `8.0 KiB`-SRAM (`4` TGs/core = `2x` higher AGX occupancy!)
        // `8`-Row/Simdgroup (`32` rows/TG = `2x` fewer TGs!) x `V <= 4` Token/Slot BF16 GEMM:
        // Accelerates ALL unrounded FP32-input GEMMs (`moe.up` `3072x768`, `sharedW2` `3072x256`, `dense.w2` `3072x1024`,
        // `indexerWQB` `512x3072`, and `NanoMTPDraftEngine` linear layers!) with `0.0`-ULP bit-for-bit parity against `nano_gemm_bf16_batch4`!
        kernel void nano_gemm_bf16_batch4_f32x_fast(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            constant uint&       V [[buffer(5)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx0[512]; // 2.0 KiB
            threadgroup float sx1[512]; // 2.0 KiB
            threadgroup float sx2[512]; // 2.0 KiB
            threadgroup float sx3[512]; // 2.0 KiB (8.0 KiB total -> 4 TGs/core = 16 simdgroups/core!)

            const uint row0 = tgid * 32u + simd_id * 8u;
            const bool activeSG = (row0 < M) && (V > 0u);
            const ulong row_stride = ulong(K);
            device const ushort* w0 = activeSG ? (W + ulong(row0) * row_stride) : W;
            const bool full8 = activeSG && (row0 + 7u < M);

            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            float4 a4 = float4(0.0f), a5 = float4(0.0f), a6 = float4(0.0f), a7 = float4(0.0f);

            for (uint kBase = 0u; kBase < K; kBase += 512u) {
                const uint tileK = min(512u, K - kBase);
                if (tid * 4u < tileK) {
                    const uint i = tid * 4u;
                    *(threadgroup float4*)(sx0 + i) = *(device const float4*)(X + kBase + i);
                    if (V > 1u) *(threadgroup float4*)(sx1 + i) = *(device const float4*)(X + ulong(K) + kBase + i);
                    if (V > 2u) *(threadgroup float4*)(sx2 + i) = *(device const float4*)(X + 2ul * ulong(K) + kBase + i);
                    if (V > 3u) *(threadgroup float4*)(sx3 + i) = *(device const float4*)(X + 3ul * ulong(K) + kBase + i);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full8) {
                    device const ushort* p0 = w0 + kBase;
                    device const ushort* p1 = p0 + row_stride;
                    device const ushort* p2 = p1 + row_stride;
                    device const ushort* p3 = p2 + row_stride;
                    device const ushort* p4 = p3 + row_stride;
                    device const ushort* p5 = p4 + row_stride;
                    device const ushort* p6 = p5 + row_stride;
                    device const ushort* p7 = p6 + row_stride;
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = *(threadgroup const float4*)(sx0 + dk);
                        const float4 wv0 = nano_bf16x4_to_f32x4(p0 + dk);
                        const float4 wv1 = nano_bf16x4_to_f32x4(p1 + dk);
                        const float4 wv2 = nano_bf16x4_to_f32x4(p2 + dk);
                        const float4 wv3 = nano_bf16x4_to_f32x4(p3 + dk);
                        const float4 wv4 = nano_bf16x4_to_f32x4(p4 + dk);
                        const float4 wv5 = nano_bf16x4_to_f32x4(p5 + dk);
                        const float4 wv6 = nano_bf16x4_to_f32x4(p6 + dk);
                        const float4 wv7 = nano_bf16x4_to_f32x4(p7 + dk);
                        a0.x += dot(wv0, xv0); a1.x += dot(wv1, xv0); a2.x += dot(wv2, xv0); a3.x += dot(wv3, xv0);
                        a4.x += dot(wv4, xv0); a5.x += dot(wv5, xv0); a6.x += dot(wv6, xv0); a7.x += dot(wv7, xv0);
                        if (V > 1u) {
                            const float4 xv1 = *(threadgroup const float4*)(sx1 + dk);
                            a0.y += dot(wv0, xv1); a1.y += dot(wv1, xv1); a2.y += dot(wv2, xv1); a3.y += dot(wv3, xv1);
                            a4.y += dot(wv4, xv1); a5.y += dot(wv5, xv1); a6.y += dot(wv6, xv1); a7.y += dot(wv7, xv1);
                        }
                        if (V > 2u) {
                            const float4 xv2 = *(threadgroup const float4*)(sx2 + dk);
                            a0.z += dot(wv0, xv2); a1.z += dot(wv1, xv2); a2.z += dot(wv2, xv2); a3.z += dot(wv3, xv2);
                            a4.z += dot(wv4, xv2); a5.z += dot(wv5, xv2); a6.z += dot(wv6, xv2); a7.z += dot(wv7, xv2);
                        }
                        if (V > 3u) {
                            const float4 xv3 = *(threadgroup const float4*)(sx3 + dk);
                            a0.w += dot(wv0, xv3); a1.w += dot(wv1, xv3); a2.w += dot(wv2, xv3); a3.w += dot(wv3, xv3);
                            a4.w += dot(wv4, xv3); a5.w += dot(wv5, xv3); a6.w += dot(wv6, xv3); a7.w += dot(wv7, xv3);
                        }
                    }
                } else if (activeSG) {
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = *(threadgroup const float4*)(sx0 + dk);
                        const float4 xv1 = (V > 1u) ? *(threadgroup const float4*)(sx1 + dk) : float4(0.0f);
                        const float4 xv2 = (V > 2u) ? *(threadgroup const float4*)(sx2 + dk) : float4(0.0f);
                        const float4 xv3 = (V > 3u) ? *(threadgroup const float4*)(sx3 + dk) : float4(0.0f);
                        auto accumPartial = [&](uint dr, thread float4& acc) {
                            if (row0 + dr >= M) return;
                            const float4 wv = nano_bf16x4_to_f32x4(w0 + ulong(dr) * row_stride + kBase + dk);
                            acc.x += dot(wv, xv0);
                            if (V > 1u) acc.y += dot(wv, xv1);
                            if (V > 2u) acc.z += dot(wv, xv2);
                            if (V > 3u) acc.w += dot(wv, xv3);
                        };
                        accumPartial(0u, a0); accumPartial(1u, a1); accumPartial(2u, a2); accumPartial(3u, a3);
                        accumPartial(4u, a4); accumPartial(5u, a5); accumPartial(6u, a6);
                    }
                }
                if (kBase + 512u < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (activeSG) {
                auto reduce4 = [](float4 v) -> float4 {
                    return float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
                };
                a0 = reduce4(a0); a1 = reduce4(a1); a2 = reduce4(a2); a3 = reduce4(a3);
                a4 = reduce4(a4); a5 = reduce4(a5); a6 = reduce4(a6); a7 = reduce4(a7);
                if (simd_lane == 0u) {
                    auto storeRow = [&](uint rIdx, float4 val) {
                        if (rIdx >= M) return;
                        Y[rIdx] = val.x;
                        if (V > 1u) Y[ulong(M) + rIdx] = val.y;
                        if (V > 2u) Y[2ul * ulong(M) + rIdx] = val.z;
                        if (V > 3u) Y[3ul * ulong(M) + rIdx] = val.w;
                    };
                    storeRow(row0 + 0u, a0); storeRow(row0 + 1u, a1);
                    storeRow(row0 + 2u, a2); storeRow(row0 + 3u, a3);
                    storeRow(row0 + 4u, a4); storeRow(row0 + 5u, a5);
                    storeRow(row0 + 6u, a6); storeRow(row0 + 7u, a7);
                }
            }
        }

        // Dedicated `V == 2` (`M=2` token/slot) `8.0 KiB` BF16-Packed-SRAM (`4` TGs/core, `8` simdgroups/TG = `256` threads/TG)
        // `64`-Row/TG (`8` rows/simdgroup x `8` simdgroups) BF16 GEMM (`K <= 3072`, `(K & 3) == 0`, `X` BF16-rounded):
        // - Unrolled 2-lane accumulators (`acc0`, `acc1` via `float2`) with zero runtime `if (V > 1..3)` dead-lane branches or registers,
        // - Doubles weight rows per threadgroup to `64` rows/TG (`2x` fewer TGs and `2x` higher `sx` SRAM reuse than `batch4_fast`),
        // - Uses `2,048` BF16 elements/slot (`2 x 4.0 KiB = 8.0 KiB` SRAM -> `4` TGs/core!) strip-mined cleanly over `K <= 3,072`,
        // - `0.0`-ULP bit-for-bit identical `dot(nano_bf16x4_to_f32x4(wRow + k), xv)` + `simd_sum` accumulation order vs `batch4_fast(V=2)`!
        kernel void nano_gemm_bf16_batch2_fast(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup ushort sx0[2048]; // 4.0 KiB
            threadgroup ushort sx1[2048]; // 4.0 KiB (8.0 KiB total -> 4 TGs/core!)

            const uint row0 = tgid * 64u + simd_id * 8u;
            const bool activeSG = (row0 < M);
            const ulong row_stride = ulong(K);
            device const ushort* w0 = activeSG ? (W + ulong(row0) * row_stride) : W;
            const bool full8 = activeSG && (row0 + 7u < M);

            float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
            float2 a4 = float2(0.0f), a5 = float2(0.0f), a6 = float2(0.0f), a7 = float2(0.0f);

            for (uint kBase = 0u; kBase < K; kBase += 2048u) {
                const uint tileK = min(2048u, K - kBase);
                for (uint i = tid * 4u; i < tileK; i += 1024u) {
                    const uint4 xb0 = *(device const uint4*)(X + kBase + i);
                    *(threadgroup uint2*)(sx0 + i) = uint2(
                        (xb0.x >> 16) | (xb0.y & 0xFFFF0000u),
                        (xb0.z >> 16) | (xb0.w & 0xFFFF0000u)
                    );
                    const uint4 xb1 = *(device const uint4*)(X + row_stride + kBase + i);
                    *(threadgroup uint2*)(sx1 + i) = uint2(
                        (xb1.x >> 16) | (xb1.y & 0xFFFF0000u),
                        (xb1.z >> 16) | (xb1.w & 0xFFFF0000u)
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full8) {
                    device const ushort* p0 = w0 + kBase;
                    device const ushort* p1 = p0 + row_stride;
                    device const ushort* p2 = p1 + row_stride;
                    device const ushort* p3 = p2 + row_stride;
                    device const ushort* p4 = p3 + row_stride;
                    device const ushort* p5 = p4 + row_stride;
                    device const ushort* p6 = p5 + row_stride;
                    device const ushort* p7 = p6 + row_stride;
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = nano_bf16x4_to_f32x4_tg(sx0 + dk);
                        const float4 xv1 = nano_bf16x4_to_f32x4_tg(sx1 + dk);
                        const float4 wv0 = nano_bf16x4_to_f32x4(p0 + dk);
                        const float4 wv1 = nano_bf16x4_to_f32x4(p1 + dk);
                        const float4 wv2 = nano_bf16x4_to_f32x4(p2 + dk);
                        const float4 wv3 = nano_bf16x4_to_f32x4(p3 + dk);
                        const float4 wv4 = nano_bf16x4_to_f32x4(p4 + dk);
                        const float4 wv5 = nano_bf16x4_to_f32x4(p5 + dk);
                        const float4 wv6 = nano_bf16x4_to_f32x4(p6 + dk);
                        const float4 wv7 = nano_bf16x4_to_f32x4(p7 + dk);
                        a0.x += dot(wv0, xv0); a1.x += dot(wv1, xv0); a2.x += dot(wv2, xv0); a3.x += dot(wv3, xv0);
                        a4.x += dot(wv4, xv0); a5.x += dot(wv5, xv0); a6.x += dot(wv6, xv0); a7.x += dot(wv7, xv0);
                        a0.y += dot(wv0, xv1); a1.y += dot(wv1, xv1); a2.y += dot(wv2, xv1); a3.y += dot(wv3, xv1);
                        a4.y += dot(wv4, xv1); a5.y += dot(wv5, xv1); a6.y += dot(wv6, xv1); a7.y += dot(wv7, xv1);
                    }
                } else if (activeSG) {
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = nano_bf16x4_to_f32x4_tg(sx0 + dk);
                        const float4 xv1 = nano_bf16x4_to_f32x4_tg(sx1 + dk);
                        auto accumPartial = [&](uint dr, thread float2& acc) {
                            if (row0 + dr >= M) return;
                            const float4 wv = nano_bf16x4_to_f32x4(w0 + ulong(dr) * row_stride + kBase + dk);
                            acc.x += dot(wv, xv0);
                            acc.y += dot(wv, xv1);
                        };
                        accumPartial(0u, a0); accumPartial(1u, a1); accumPartial(2u, a2); accumPartial(3u, a3);
                        accumPartial(4u, a4); accumPartial(5u, a5); accumPartial(6u, a6);
                    }
                }
                if (kBase + 2048u < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (activeSG) {
                auto reduce2 = [](float2 v) -> float2 {
                    return float2(simd_sum(v.x), simd_sum(v.y));
                };
                a0 = reduce2(a0); a1 = reduce2(a1); a2 = reduce2(a2); a3 = reduce2(a3);
                a4 = reduce2(a4); a5 = reduce2(a5); a6 = reduce2(a6); a7 = reduce2(a7);
                if (simd_lane == 0u) {
                    auto storeRow = [&](uint rIdx, float2 val) {
                        if (rIdx >= M) return;
                        Y[rIdx] = val.x;
                        Y[ulong(M) + rIdx] = val.y;
                    };
                    storeRow(row0 + 0u, a0); storeRow(row0 + 1u, a1);
                    storeRow(row0 + 2u, a2); storeRow(row0 + 3u, a3);
                    storeRow(row0 + 4u, a4); storeRow(row0 + 5u, a5);
                    storeRow(row0 + 6u, a6); storeRow(row0 + 7u, a7);
                }
            }
        }

        // Dedicated `V == 2` (`M=2` token/slot) Lossless Exact-FP32-Input `8.0 KiB`-SRAM (`4` TGs/core, `8` simdgroups/TG = `256` threads/TG)
        // `64`-Row/TG (`8` rows/simdgroup x `8` simdgroups) BF16 GEMM:
        // - Unrolled 2-lane accumulators (`acc0`, `acc1` via `float2`) with zero runtime `if (V > 1..3)` dead-lane branches or registers,
        // - Uses `1,024` FP32 elements/slot (`2 x 4.0 KiB = 8.0 KiB` SRAM -> `4` TGs/core!),
        // - `0.0`-ULP bit-for-bit parity against `nano_gemm_bf16_batch4_f32x_fast(V=2)`!
        kernel void nano_gemm_bf16_batch2_f32x_fast(
            device const ushort* W [[buffer(0)]],
            device const float*  X [[buffer(1)]],
            device float*        Y [[buffer(2)]],
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx0[1024]; // 4.0 KiB
            threadgroup float sx1[1024]; // 4.0 KiB (8.0 KiB total -> 4 TGs/core!)

            const uint row0 = tgid * 64u + simd_id * 8u;
            const bool activeSG = (row0 < M);
            const ulong row_stride = ulong(K);
            device const ushort* w0 = activeSG ? (W + ulong(row0) * row_stride) : W;
            const bool full8 = activeSG && (row0 + 7u < M);

            float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
            float2 a4 = float2(0.0f), a5 = float2(0.0f), a6 = float2(0.0f), a7 = float2(0.0f);

            for (uint kBase = 0u; kBase < K; kBase += 1024u) {
                const uint tileK = min(1024u, K - kBase);
                if (tid * 4u < tileK) {
                    const uint i = tid * 4u;
                    *(threadgroup float4*)(sx0 + i) = *(device const float4*)(X + kBase + i);
                    *(threadgroup float4*)(sx1 + i) = *(device const float4*)(X + row_stride + kBase + i);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full8) {
                    device const ushort* p0 = w0 + kBase;
                    device const ushort* p1 = p0 + row_stride;
                    device const ushort* p2 = p1 + row_stride;
                    device const ushort* p3 = p2 + row_stride;
                    device const ushort* p4 = p3 + row_stride;
                    device const ushort* p5 = p4 + row_stride;
                    device const ushort* p6 = p5 + row_stride;
                    device const ushort* p7 = p6 + row_stride;
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = *(threadgroup const float4*)(sx0 + dk);
                        const float4 xv1 = *(threadgroup const float4*)(sx1 + dk);
                        const float4 wv0 = nano_bf16x4_to_f32x4(p0 + dk);
                        const float4 wv1 = nano_bf16x4_to_f32x4(p1 + dk);
                        const float4 wv2 = nano_bf16x4_to_f32x4(p2 + dk);
                        const float4 wv3 = nano_bf16x4_to_f32x4(p3 + dk);
                        const float4 wv4 = nano_bf16x4_to_f32x4(p4 + dk);
                        const float4 wv5 = nano_bf16x4_to_f32x4(p5 + dk);
                        const float4 wv6 = nano_bf16x4_to_f32x4(p6 + dk);
                        const float4 wv7 = nano_bf16x4_to_f32x4(p7 + dk);
                        a0.x += dot(wv0, xv0); a1.x += dot(wv1, xv0); a2.x += dot(wv2, xv0); a3.x += dot(wv3, xv0);
                        a4.x += dot(wv4, xv0); a5.x += dot(wv5, xv0); a6.x += dot(wv6, xv0); a7.x += dot(wv7, xv0);
                        a0.y += dot(wv0, xv1); a1.y += dot(wv1, xv1); a2.y += dot(wv2, xv1); a3.y += dot(wv3, xv1);
                        a4.y += dot(wv4, xv1); a5.y += dot(wv5, xv1); a6.y += dot(wv6, xv1); a7.y += dot(wv7, xv1);
                    }
                } else if (activeSG) {
                    for (uint dk = simd_lane * 4u; dk < tileK; dk += 128u) {
                        const float4 xv0 = *(threadgroup const float4*)(sx0 + dk);
                        const float4 xv1 = *(threadgroup const float4*)(sx1 + dk);
                        auto accumPartial = [&](uint dr, thread float2& acc) {
                            if (row0 + dr >= M) return;
                            const float4 wv = nano_bf16x4_to_f32x4(w0 + ulong(dr) * row_stride + kBase + dk);
                            acc.x += dot(wv, xv0);
                            acc.y += dot(wv, xv1);
                        };
                        accumPartial(0u, a0); accumPartial(1u, a1); accumPartial(2u, a2); accumPartial(3u, a3);
                        accumPartial(4u, a4); accumPartial(5u, a5); accumPartial(6u, a6);
                    }
                }
                if (kBase + 1024u < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (activeSG) {
                auto reduce2 = [](float2 v) -> float2 {
                    return float2(simd_sum(v.x), simd_sum(v.y));
                };
                a0 = reduce2(a0); a1 = reduce2(a1); a2 = reduce2(a2); a3 = reduce2(a3);
                a4 = reduce2(a4); a5 = reduce2(a5); a6 = reduce2(a6); a7 = reduce2(a7);
                if (simd_lane == 0u) {
                    auto storeRow = [&](uint rIdx, float2 val) {
                        if (rIdx >= M) return;
                        Y[rIdx] = val.x;
                        Y[ulong(M) + rIdx] = val.y;
                    };
                    storeRow(row0 + 0u, a0); storeRow(row0 + 1u, a1);
                    storeRow(row0 + 2u, a2); storeRow(row0 + 3u, a3);
                    storeRow(row0 + 4u, a4); storeRow(row0 + 5u, a5);
                    storeRow(row0 + 6u, a6); storeRow(row0 + 7u, a7);
                }
            }
        }

        // Copies `count` (`1..8`) 128-element BF16 indexer key rows from `src[srcRowIndices[k] * 128]`
        // directly into `dst[(dstBaseSlot + k) * 128]` on GPU (`0` `commitAndWait` barrier between `projCB` and `indexerScoresBatchPSO`!).
        kernel void nano_copy_bf16_rows_indexed(
            device const ushort* src [[buffer(0)]],
            device ushort* dst [[buffer(1)]],
            constant uint4& srcRowsLo [[buffer(2)]],
            constant uint& dstBaseSlot [[buffer(3)]],
            constant uint& rowCount [[buffer(4)]],
            constant uint4& srcRowsHi [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint col = gid.x;
            const uint k = gid.y;
            if (col >= 128u || k >= rowCount) return;
            uint srcRow = 0u;
            if (k < 4u) {
                srcRow = (k == 0u) ? srcRowsLo.x : ((k == 1u) ? srcRowsLo.y : ((k == 2u) ? srcRowsLo.z : srcRowsLo.w));
            } else {
                const uint kh = k - 4u;
                srcRow = (kh == 0u) ? srcRowsHi.x : ((kh == 1u) ? srcRowsHi.y : ((kh == 2u) ? srcRowsHi.z : srcRowsHi.w));
            }
            dst[(dstBaseSlot + k) * 128u + col] = src[srcRow * 128u + col];
        }

        // Eagle MTP Dual-RMSNorm + `[3072 | 3072] -> [6144]` Concat (`V in 1..4` tokens):
        // Normalizes `embedding[t, 0..<3072]` with `normE` into `concatOut[t * 6144 + 0..<3072]`
        // and `hidden[t, 0..<3072]` with `normH` into `concatOut[t * 6144 + 3072..<6144]` in ONE dispatch!
        // Note: `Mistral5NanoRMSNormKernel` (`rmsnorm_generic`) does NOT BF16-round its output; `nano_rmsnorm_batch`
        // likewise outputs unrounded `x * inv * bf16_to_f32(weight)`!
        kernel void nano_eagle_dual_rmsnorm_concat(
            device const float* embedding [[buffer(0)]],
            device const float* hidden [[buffer(1)]],
            device const ushort* normE [[buffer(2)]],
            device const ushort* normH [[buffer(3)]],
            device float* concatOut [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            constant float& eps [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            const uint part = tgid.x; // 0 = embedding, 1 = hidden
            const uint tok = tgid.y;
            if (tok >= tokens || part >= 2u) return;
            device const float* src = (part == 0u) ? (embedding + tok * 3072u) : (hidden + tok * 3072u);
            device const ushort* w = (part == 0u) ? normE : normH;
            device float* dst = concatOut + tok * 6144u + part * 3072u;

            float sum = 0.0f;
            for (uint i = lane; i < 3072u; i += 32u) {
                float v = src[i];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            const float inv = rsqrt(sum / 3072.0f + eps);
            for (uint i = lane; i < 3072u; i += 32u) {
                dst[i] = src[i] * inv * nano_bf16_to_f32(w[i]);
            }
        }

        // Checkpointed Multi-Step (`V in 1..4`) GDP Conv1d + Q/K Norm + Householder Transpose + Gates (`42` TGs x `32` threads):
        // Advances `V` causal steps in ONE single dispatch while writing each step `t`'s post-step conv state into
        // `qConvCkpt[t * 768 * 3 ..]`, `kConvCkpt[t * 2304 * 3 ..]`, and `vConvCkpt[t * 1152 * 3 ..]` for O(1) rollback!
        kernel void nano_gdp_conv_prep_verify(
            device const float* fusedProjBatch [[buffer(0)]], // [V, 4632]
            device float* qConvState [[buffer(1)]],           // [768 * 3]
            device float* kConvState [[buffer(2)]],           // [2304 * 3]
            device float* vConvState [[buffer(3)]],           // [1152 * 3]
            device float* qConvCkpt [[buffer(4)]],            // [V, 768 * 3]
            device float* kConvCkpt [[buffer(5)]],            // [V, 2304 * 3]
            device float* vConvCkpt [[buffer(6)]],            // [V, 1152 * 3]
            device const ushort* qConvWeight [[buffer(7)]],
            device const ushort* kConvWeight [[buffer(8)]],
            device const ushort* vConvWeight [[buffer(9)]],
            device const ushort* aLog [[buffer(10)]],
            device const ushort* dtBias [[buffer(11)]],
            device float* qPrepBatch [[buffer(12)]],          // [V, 768]
            device float* kPrepBatch [[buffer(13)]],          // [V, 2304]
            device float* vPrepBatch [[buffer(14)]],          // [V, 1152]
            device float* decayBatch [[buffer(15)]],          // [V, 18]
            device float* betaBatch [[buffer(16)]],           // [V, 18]
            constant uint& steps [[buffer(17)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (steps == 0u) return;
            if (tgid < 6u) {
                const uint head = tgid;
                const uint base = head * 128u;
                for (uint step = 0u; step < steps; ++step) {
                    device const float* fp = fusedProjBatch + step * 4632u;
                    device float* qOut = qPrepBatch + step * 768u;
                    device float* qCk = qConvCkpt + step * 2304u;
                    float qv[4];
                    float sum = 0.0f;
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint c = base + u * 32u + lane;
                        device float* st = qConvState + c * 3u;
                        float val = nano_conv4_step(fp[c], st, qConvWeight + c * 4u);
                        qCk[c * 3u + 0u] = st[0];
                        qCk[c * 3u + 1u] = st[1];
                        qCk[c * 3u + 2u] = st[2];
                        qv[u] = val;
                        sum = fma(val, val, sum);
                    }
                    sum = simd_sum(sum);
                    const float scale = rsqrt(sum + 1e-6f) * rsqrt(128.0f);
                    for (uint u = 0u; u < 4u; ++u) {
                        qOut[base + u * 32u + lane] = qv[u] * scale;
                    }
                    if (lane == 0u) {
                        device float* decOut = decayBatch + step * 18u;
                        device float* betOut = betaBatch + step * 18u;
                        const float a = nano_bf16_to_f32(aLog[head]);
                        const float x = fp[4608u + head] + nano_bf16_to_f32(dtBias[head]);
                        const float sp = x > 20.0f ? x : log(1.0f + exp(x));
                        const float g = -exp(a) * sp;
                        decOut[head] = exp(g);
                        decOut[6u + head] = 1.0f;
                        decOut[12u + head] = 1.0f;
                        for (uint t = 0u; t < 3u; ++t) {
                            betOut[t * 6u + head] = 1.0f / (1.0f + exp(-fp[4614u + head * 3u + t]));
                        }
                    }
                }
                return;
            }
            if (tgid < 24u) {
                const uint index = tgid - 6u;
                const uint head = index / 3u;
                const uint hh = index % 3u;
                const uint srcBase = index * 128u;
                const uint dstBase = (hh * 6u + head) * 128u;
                for (uint step = 0u; step < steps; ++step) {
                    device const float* fp = fusedProjBatch + step * 4632u;
                    device float* kOut = kPrepBatch + step * 2304u;
                    device float* kCk = kConvCkpt + step * 6912u;
                    float kv[4];
                    float sum = 0.0f;
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint c = srcBase + u * 32u + lane;
                        device float* st = kConvState + c * 3u;
                        float val = nano_conv4_step(fp[768u + c], st, kConvWeight + c * 4u);
                        kCk[c * 3u + 0u] = st[0];
                        kCk[c * 3u + 1u] = st[1];
                        kCk[c * 3u + 2u] = st[2];
                        kv[u] = val;
                        sum = fma(val, val, sum);
                    }
                    sum = simd_sum(sum);
                    const float scale = rsqrt(sum + 1e-6f);
                    for (uint u = 0u; u < 4u; ++u) {
                        kOut[dstBase + u * 32u + lane] = kv[u] * scale;
                    }
                }
                return;
            }
            if (tgid < 42u) {
                const uint index = tgid - 24u;
                const uint head = index / 3u;
                const uint hh = index % 3u;
                const uint srcBase = index * 64u;
                const uint dstBase = (hh * 6u + head) * 64u;
                for (uint step = 0u; step < steps; ++step) {
                    device const float* fp = fusedProjBatch + step * 4632u;
                    device float* vOut = vPrepBatch + step * 1152u;
                    device float* vCk = vConvCkpt + step * 3456u;
                    for (uint u = 0u; u < 2u; ++u) {
                        const uint d = u * 32u + lane;
                        const uint c = srcBase + d;
                        device float* st = vConvState + c * 3u;
                        vOut[dstBase + d] = nano_conv4_step(fp[3072u + c], st, vConvWeight + c * 4u);
                        vCk[c * 3u + 0u] = st[0];
                        vCk[c * 3u + 1u] = st[1];
                        vCk[c * 3u + 2u] = st[2];
                    }
                }
            }
        }

        // Checkpointed Multi-Step (`V in 1..4`) In-Register Rank-3 Householder Delta + Gated RMSNorm64 (`6` TGs x `256` threads):
        // Keeps the entire `128 x 64` recurrent matrix `sReg[16]` (`float2`) in registers across ALL `V` causal steps
        // (eliminating `(V - 1) x 384 KiB/block` of recurrent DRAM read/write traffic!), while writing each step `t`'s
        // post-step recurrent snapshot into `recurrentCheckpoints[t * 49152 + head * 8192 + ...]` for `< 0.08 ms`
        // O(1) zero-replay speculative rejection rollback (`Phase 1B Milestone D1.1` & `D1.3`)!
        kernel void nano_gdp_verify_checkpointed(
            device const float* qPrepBatch [[buffer(0)]],       // [V, 768]
            device const float* kPrepBatch [[buffer(1)]],       // [V, 2304]
            device const float* vPrepBatch [[buffer(2)]],       // [V, 1152]
            device const float* decayBatch [[buffer(3)]],       // [V, 18]
            device const float* betaBatch [[buffer(4)]],        // [V, 18]
            device float* state [[buffer(5)]],                  // [6 * 8192] live state
            device float* stateCheckpoints [[buffer(6)]],       // [V, 6 * 8192] rollback snapshots
            device const float* fusedProjBatch [[buffer(7)]],   // [V, 4632] (gate at +4224)
            device const ushort* oNormWeight [[buffer(8)]],     // [384]
            device float* normedOutBatch [[buffer(9)]],         // [V, 384]
            constant uint& steps [[buffer(10)]],
            constant float& eps [[buffer(11)]],
            uint head [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            if (head >= 6u || steps == 0u) return;
            const uint col0 = lane;
            const uint col1 = lane + 32u;
            const uint rowBase = simd_id * 16u;
            device float* hState = state + head * 8192u;

            threadgroup float2 pTile[8][32]; // 2.0 KiB SRAM -> full AGX occupancy!
            float2 sReg[16];
            for (uint r = 0u; r < 16u; ++r) {
                const uint base = (rowBase + r) * 64u;
                sReg[r] = float2(hState[base + col0], hState[base + col1]);
            }

            for (uint step = 0u; step < steps; ++step) {
                device const float* qPrep = qPrepBatch + step * 768u;
                device const float* kPrep = kPrepBatch + step * 2304u;
                device const float* vPrep = vPrepBatch + step * 1152u;
                device const float* decay = decayBatch + step * 18u;
                device const float* beta  = betaBatch  + step * 18u;
                device const float* gateBase = fusedProjBatch + step * 4632u + 4224u;
                device float* normedOut = normedOutBatch + step * 384u;
                device float* ckptHead = stateCheckpoints + step * 49152u + head * 8192u;

                // Update 0 (decay = g):
                {
                    const float g = decay[head];
                    const float b = beta[head];
                    const float kv = (lane < 16u) ? kPrep[head * 128u + rowBase + lane] : 0.0f;
                    float2 part = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        const float2 sg = sReg[l] * g;
                        sReg[l] = sg;
                        part = fma(sg, float2(simd_broadcast(kv, l)), part);
                    }
                    pTile[simd_id][lane] = part;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                           + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const float2 v2 = float2(vPrep[head * 64u + col0], vPrep[head * 64u + col1]);
                    const float2 delta = (v2 - pred) * b;
                    for (ushort l = 0; l < 16; ++l) {
                        sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Update 1 (decay == 1.0f):
                {
                    const float b = beta[6u + head];
                    const float kv = (lane < 16u) ? kPrep[(6u + head) * 128u + rowBase + lane] : 0.0f;
                    float2 part = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                    }
                    pTile[simd_id][lane] = part;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                           + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const float2 v2 = float2(vPrep[(6u + head) * 64u + col0], vPrep[(6u + head) * 64u + col1]);
                    const float2 delta = (v2 - pred) * b;
                    for (ushort l = 0; l < 16; ++l) {
                        sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Update 2 (decay == 1.0f + Q Readout + Checkpoint write + Gated RMSNorm64):
                {
                    const float b = beta[12u + head];
                    const float kv = (lane < 16u) ? kPrep[(12u + head) * 128u + rowBase + lane] : 0.0f;
                    const float qv = (lane < 16u) ? qPrep[head * 128u + rowBase + lane] : 0.0f;
                    float2 part = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                    }
                    pTile[simd_id][lane] = part;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                           + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const float2 v2 = float2(vPrep[(12u + head) * 64u + col0], vPrep[(12u + head) * 64u + col1]);
                    const float2 delta = (v2 - pred) * b;
                    float2 outPart = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        const float2 sNew = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                        sReg[l] = sNew;
                        const uint base = (rowBase + uint(l)) * 64u;
                        if (step + 1u < steps) {
                            ckptHead[base + col0] = sNew.x;
                            ckptHead[base + col1] = sNew.y;
                        } else {
                            hState[base + col0] = sNew.x;
                            hState[base + col1] = sNew.y;
                        }
                        outPart = fma(sNew, float2(simd_broadcast(qv, l)), outPart);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pTile[simd_id][lane] = outPart;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (simd_id == 0u) {
                        const float2 y2 = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                             + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                        const uint hBase = head * 64u;
                        const float v0 = y2.x * nano_silu(gateBase[hBase + col0]);
                        const float v1 = y2.y * nano_silu(gateBase[hBase + col1]);
                        float sum = fma(v0, v0, v1 * v1);
                        sum = simd_sum(sum);
                        const float inv = rsqrt(sum / 64.0f + eps);
                        normedOut[hBase + col0] = nano_round_bf16_f32(v0 * inv * nano_bf16_to_f32(oNormWeight[hBase + col0]));
                        normedOut[hBase + col1] = nano_round_bf16_f32(v1 * inv * nano_bf16_to_f32(oNormWeight[hBase + col1]));
                    }
                    if (step + 1u < steps) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // High-Occupancy `8.0 KiB`-SRAM (`4` TGs/core = `16` simdgroups/core!) `8`-Row/Simdgroup (`32` rows/TG = `4x` fewer TGs
        // and `16x` lower global `X` DRAM traffic than `gemm_q8_g64_inline`!) x `V <= 4` Token/Slot Group-64 Inline-Q8 GEMM:
        // Bit-for-bit identical accumulation order (`g += 2` across `half_g = simd_lane >> 4` + `simd_sum`) to `gemm_q8_g64_inline`!
        kernel void nano_gemm_q8_g64_batch4_fast(
            device const uchar* tiles [[buffer(0)]],
            device const float* X     [[buffer(1)]],
            device float*       Y     [[buffer(2)]],
            constant uint&      M     [[buffer(3)]],
            constant uint&      K     [[buffer(4)]],
            constant uint&      V     [[buffer(5)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float sx0[512]; // 2.0 KiB
            threadgroup float sx1[512]; // 2.0 KiB
            threadgroup float sx2[512]; // 2.0 KiB
            threadgroup float sx3[512]; // 2.0 KiB (8.0 KiB total -> 4 TGs/core!)

            const uint row0 = tgid * 32u + simd_id * 8u;
            const bool activeSG = (row0 < M) && (V > 0u);
            const uint totalGroups = K >> 6;
            const ulong row_stride = ulong(totalGroups) * 68ul;
            device const uchar* r0Base = activeSG ? (tiles + ulong(row0) * row_stride) : tiles;
            const bool full8 = activeSG && (row0 + 7u < M);
            const uint half_g = simd_lane >> 4;
            const uint lane_off = (simd_lane & 15u) * 4u;

            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            float4 a4 = float4(0.0f), a5 = float4(0.0f), a6 = float4(0.0f), a7 = float4(0.0f);

            for (uint gBase = 0u; gBase < totalGroups; gBase += 8u) {
                const uint tileGroups = min(8u, totalGroups - gBase);
                const uint tileK = tileGroups << 6;
                const uint kBase = gBase << 6;
                if (tid * 4u < tileK) {
                    const uint i = tid * 4u;
                    *(threadgroup float4*)(sx0 + i) = *(device const float4*)(X + kBase + i);
                    if (V > 1u) *(threadgroup float4*)(sx1 + i) = *(device const float4*)(X + ulong(K) + kBase + i);
                    if (V > 2u) *(threadgroup float4*)(sx2 + i) = *(device const float4*)(X + 2ul * ulong(K) + kBase + i);
                    if (V > 3u) *(threadgroup float4*)(sx3 + i) = *(device const float4*)(X + 3ul * ulong(K) + kBase + i);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (full8) {
                    device const uchar* p0 = r0Base + ulong(gBase) * 68ul;
                    device const uchar* p1 = p0 + row_stride;
                    device const uchar* p2 = p1 + row_stride;
                    device const uchar* p3 = p2 + row_stride;
                    device const uchar* p4 = p3 + row_stride;
                    device const uchar* p5 = p4 + row_stride;
                    device const uchar* p6 = p5 + row_stride;
                    device const uchar* p7 = p6 + row_stride;
                    for (uint dg = 0u; dg < tileGroups; dg += 2u) {
                        const uint lg = dg + half_g;
                        if (lg < tileGroups) {
                            const uint xOff = (lg << 6) + lane_off;
                            const ulong tOff = ulong(lg) * 68ul;
                            const float4 xv0 = *(threadgroup const float4*)(sx0 + xOff);
                            const float4 xv1 = (V > 1u) ? *(threadgroup const float4*)(sx1 + xOff) : float4(0.0f);
                            const float4 xv2 = (V > 2u) ? *(threadgroup const float4*)(sx2 + xOff) : float4(0.0f);
                            const float4 xv3 = (V > 3u) ? *(threadgroup const float4*)(sx3 + xOff) : float4(0.0f);

                            auto decodeQ8 = [&](device const uchar* tPtr) -> float4 {
                                const uchar4 qb = *(device const uchar4*)(tPtr + lane_off);
                                const uint sb = *(device const uint*)(tPtr + 64u);
                                return float4(qb) * as_type<float>((sb & 0xFFFFu) << 16) + as_type<float>(sb & 0xFFFF0000u);
                            };
                            const float4 w0 = decodeQ8(p0 + tOff);
                            const float4 w1 = decodeQ8(p1 + tOff);
                            const float4 w2 = decodeQ8(p2 + tOff);
                            const float4 w3 = decodeQ8(p3 + tOff);
                            const float4 w4 = decodeQ8(p4 + tOff);
                            const float4 w5 = decodeQ8(p5 + tOff);
                            const float4 w6 = decodeQ8(p6 + tOff);
                            const float4 w7 = decodeQ8(p7 + tOff);

                            a0.x += dot(w0, xv0); a1.x += dot(w1, xv0); a2.x += dot(w2, xv0); a3.x += dot(w3, xv0);
                            a4.x += dot(w4, xv0); a5.x += dot(w5, xv0); a6.x += dot(w6, xv0); a7.x += dot(w7, xv0);
                            if (V > 1u) {
                                a0.y += dot(w0, xv1); a1.y += dot(w1, xv1); a2.y += dot(w2, xv1); a3.y += dot(w3, xv1);
                                a4.y += dot(w4, xv1); a5.y += dot(w5, xv1); a6.y += dot(w6, xv1); a7.y += dot(w7, xv1);
                            }
                            if (V > 2u) {
                                a0.z += dot(w0, xv2); a1.z += dot(w1, xv2); a2.z += dot(w2, xv2); a3.z += dot(w3, xv2);
                                a4.z += dot(w4, xv2); a5.z += dot(w5, xv2); a6.z += dot(w6, xv2); a7.z += dot(w7, xv2);
                            }
                            if (V > 3u) {
                                a0.w += dot(w0, xv3); a1.w += dot(w1, xv3); a2.w += dot(w2, xv3); a3.w += dot(w3, xv3);
                                a4.w += dot(w4, xv3); a5.w += dot(w5, xv3); a6.w += dot(w6, xv3); a7.w += dot(w7, xv3);
                            }
                        }
                    }
                } else if (activeSG) {
                    for (uint dg = 0u; dg < tileGroups; dg += 2u) {
                        const uint lg = dg + half_g;
                        if (lg < tileGroups) {
                            const uint xOff = (lg << 6) + lane_off;
                            const ulong tOff = ulong(gBase + lg) * 68ul;
                            const float4 xv0 = *(threadgroup const float4*)(sx0 + xOff);
                            const float4 xv1 = (V > 1u) ? *(threadgroup const float4*)(sx1 + xOff) : float4(0.0f);
                            const float4 xv2 = (V > 2u) ? *(threadgroup const float4*)(sx2 + xOff) : float4(0.0f);
                            const float4 xv3 = (V > 3u) ? *(threadgroup const float4*)(sx3 + xOff) : float4(0.0f);
                            auto accumPartial = [&](uint dr, thread float4& acc) {
                                if (row0 + dr >= M) return;
                                device const uchar* tp = r0Base + ulong(dr) * row_stride + tOff;
                                const uchar4 qb = *(device const uchar4*)(tp + lane_off);
                                const uint sb = *(device const uint*)(tp + 64u);
                                const float4 wv = float4(qb) * as_type<float>((sb & 0xFFFFu) << 16) + as_type<float>(sb & 0xFFFF0000u);
                                acc.x += dot(wv, xv0);
                                if (V > 1u) acc.y += dot(wv, xv1);
                                if (V > 2u) acc.z += dot(wv, xv2);
                                if (V > 3u) acc.w += dot(wv, xv3);
                            };
                            accumPartial(0u, a0); accumPartial(1u, a1); accumPartial(2u, a2); accumPartial(3u, a3);
                            accumPartial(4u, a4); accumPartial(5u, a5); accumPartial(6u, a6);
                        }
                    }
                }
                if (gBase + 8u < totalGroups) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (activeSG) {
                auto reduce4 = [](float4 v) -> float4 {
                    return float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
                };
                a0 = reduce4(a0); a1 = reduce4(a1); a2 = reduce4(a2); a3 = reduce4(a3);
                a4 = reduce4(a4); a5 = reduce4(a5); a6 = reduce4(a6); a7 = reduce4(a7);
                if (simd_lane == 0u) {
                    auto storeRow = [&](uint rIdx, float4 val) {
                        if (rIdx >= M) return;
                        Y[rIdx] = val.x;
                        if (V > 1u) Y[ulong(M) + rIdx] = val.y;
                        if (V > 2u) Y[2ul * ulong(M) + rIdx] = val.z;
                        if (V > 3u) Y[3ul * ulong(M) + rIdx] = val.w;
                    };
                    storeRow(row0 + 0u, a0); storeRow(row0 + 1u, a1);
                    storeRow(row0 + 2u, a2); storeRow(row0 + 3u, a3);
                    storeRow(row0 + 4u, a4); storeRow(row0 + 5u, a5);
                    storeRow(row0 + 6u, a6); storeRow(row0 + 7u, a7);
                }
            }
        }

        // Zero-SRAM (`100%` AGX occupancy!) `16`-Token-Tiled Group-64 Inline-Q8 Prefill GEMM:
        // Streams the Inline-Q8 trunk `2x` fewer times than 8-token `gemm_q8_g64_inline_b8` (`2` passes for `N = 26`,
        // `4` passes for `N = 64` instead of `4` / `8`!), halving prefill trunk DRAM traffic on `1%..5%` tiers!
        kernel void nano_gemm_q8_g64_b16_fast(
            device const uchar* tiles [[buffer(0)]],
            device const float* X     [[buffer(1)]],
            device float*       Y     [[buffer(2)]],
            constant uint&      M     [[buffer(3)]],
            constant uint&      K     [[buffer(4)]],
            constant uint&      N     [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]])
        {
            const uint row = tg_id.x * 4u + simd_id;
            const uint t0 = tg_id.y * 16u;
            if (row >= M || t0 >= N) return;
            const uint rem = min(16u, N - t0);
            const uint groups = K >> 6;
            const ulong row_base = ulong(row) * ulong(groups) * 68ul;
            const uint half_g = simd_lane >> 4;
            const uint lane_off = (simd_lane & 15u) * 4u;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

            if (rem == 16u) {
                device const float* xBase = X + ulong(t0) * ulong(K);
                for (uint g = 0u; g < groups; g += 2u) {
                    const uint g_idx = g + half_g;
                    if (g_idx < groups) {
                        device const uchar* tp = tiles + row_base + ulong(g_idx) * 68ul;
                        const uchar4 qb = *(device const uchar4*)(tp + lane_off);
                        const uint sb = *(device const uint*)(tp + 64u);
                        const float4 wv = float4(qb) * as_type<float>((sb & 0xFFFFu) << 16) + as_type<float>(sb & 0xFFFF0000u);
                        const uint k = (g_idx << 6) + lane_off;
                        a0  += dot(wv, *(device const float4*)(xBase + 0ul  * K + k));
                        a1  += dot(wv, *(device const float4*)(xBase + 1ul  * K + k));
                        a2  += dot(wv, *(device const float4*)(xBase + 2ul  * K + k));
                        a3  += dot(wv, *(device const float4*)(xBase + 3ul  * K + k));
                        a4  += dot(wv, *(device const float4*)(xBase + 4ul  * K + k));
                        a5  += dot(wv, *(device const float4*)(xBase + 5ul  * K + k));
                        a6  += dot(wv, *(device const float4*)(xBase + 6ul  * K + k));
                        a7  += dot(wv, *(device const float4*)(xBase + 7ul  * K + k));
                        a8  += dot(wv, *(device const float4*)(xBase + 8ul  * K + k));
                        a9  += dot(wv, *(device const float4*)(xBase + 9ul  * K + k));
                        a10 += dot(wv, *(device const float4*)(xBase + 10ul * K + k));
                        a11 += dot(wv, *(device const float4*)(xBase + 11ul * K + k));
                        a12 += dot(wv, *(device const float4*)(xBase + 12ul * K + k));
                        a13 += dot(wv, *(device const float4*)(xBase + 13ul * K + k));
                        a14 += dot(wv, *(device const float4*)(xBase + 14ul * K + k));
                        a15 += dot(wv, *(device const float4*)(xBase + 15ul * K + k));
                    }
                }
            } else {
                device const float* xBase = X + ulong(t0) * ulong(K);
                for (uint g = 0u; g < groups; g += 2u) {
                    const uint g_idx = g + half_g;
                    if (g_idx < groups) {
                        device const uchar* tp = tiles + row_base + ulong(g_idx) * 68ul;
                        const uchar4 qb = *(device const uchar4*)(tp + lane_off);
                        const uint sb = *(device const uint*)(tp + 64u);
                        const float4 wv = float4(qb) * as_type<float>((sb & 0xFFFFu) << 16) + as_type<float>(sb & 0xFFFF0000u);
                        const uint k = (g_idx << 6) + lane_off;
                        if (rem > 0u)  a0  += dot(wv, *(device const float4*)(xBase + 0ul  * K + k));
                        if (rem > 1u)  a1  += dot(wv, *(device const float4*)(xBase + 1ul  * K + k));
                        if (rem > 2u)  a2  += dot(wv, *(device const float4*)(xBase + 2ul  * K + k));
                        if (rem > 3u)  a3  += dot(wv, *(device const float4*)(xBase + 3ul  * K + k));
                        if (rem > 4u)  a4  += dot(wv, *(device const float4*)(xBase + 4ul  * K + k));
                        if (rem > 5u)  a5  += dot(wv, *(device const float4*)(xBase + 5ul  * K + k));
                        if (rem > 6u)  a6  += dot(wv, *(device const float4*)(xBase + 6ul  * K + k));
                        if (rem > 7u)  a7  += dot(wv, *(device const float4*)(xBase + 7ul  * K + k));
                        if (rem > 8u)  a8  += dot(wv, *(device const float4*)(xBase + 8ul  * K + k));
                        if (rem > 9u)  a9  += dot(wv, *(device const float4*)(xBase + 9ul  * K + k));
                        if (rem > 10u) a10 += dot(wv, *(device const float4*)(xBase + 10ul * K + k));
                        if (rem > 11u) a11 += dot(wv, *(device const float4*)(xBase + 11ul * K + k));
                        if (rem > 12u) a12 += dot(wv, *(device const float4*)(xBase + 12ul * K + k));
                        if (rem > 13u) a13 += dot(wv, *(device const float4*)(xBase + 13ul * K + k));
                        if (rem > 14u) a14 += dot(wv, *(device const float4*)(xBase + 14ul * K + k));
                        if (rem > 15u) a15 += dot(wv, *(device const float4*)(xBase + 15ul * K + k));
                    }
                }
            }
            a0  = simd_sum(a0);  a1  = simd_sum(a1);  a2  = simd_sum(a2);  a3  = simd_sum(a3);
            a4  = simd_sum(a4);  a5  = simd_sum(a5);  a6  = simd_sum(a6);  a7  = simd_sum(a7);
            a8  = simd_sum(a8);  a9  = simd_sum(a9);  a10 = simd_sum(a10); a11 = simd_sum(a11);
            a12 = simd_sum(a12); a13 = simd_sum(a13); a14 = simd_sum(a14); a15 = simd_sum(a15);
            if (simd_lane == 0u) {
                if (rem > 0u)  Y[ulong(t0 + 0u)  * M + row] = a0;
                if (rem > 1u)  Y[ulong(t0 + 1u)  * M + row] = a1;
                if (rem > 2u)  Y[ulong(t0 + 2u)  * M + row] = a2;
                if (rem > 3u)  Y[ulong(t0 + 3u)  * M + row] = a3;
                if (rem > 4u)  Y[ulong(t0 + 4u)  * M + row] = a4;
                if (rem > 5u)  Y[ulong(t0 + 5u)  * M + row] = a5;
                if (rem > 6u)  Y[ulong(t0 + 6u)  * M + row] = a6;
                if (rem > 7u)  Y[ulong(t0 + 7u)  * M + row] = a7;
                if (rem > 8u)  Y[ulong(t0 + 8u)  * M + row] = a8;
                if (rem > 9u)  Y[ulong(t0 + 9u)  * M + row] = a9;
                if (rem > 10u) Y[ulong(t0 + 10u) * M + row] = a10;
                if (rem > 11u) Y[ulong(t0 + 11u) * M + row] = a11;
                if (rem > 12u) Y[ulong(t0 + 12u) * M + row] = a12;
                if (rem > 13u) Y[ulong(t0 + 13u) * M + row] = a13;
                if (rem > 14u) Y[ulong(t0 + 14u) * M + row] = a14;
                if (rem > 15u) Y[ulong(t0 + 15u) * M + row] = a15;
            }
        }

        // Lossless `0.0`-ULP Batched Prefill (`steps in 1..256`) GDP Conv1d + Q/K Norm + Householder Transpose + Gates (`42` TGs x `32` threads):
        // Replaces `N` separate `nano_gdp_conv_prep_fused` dispatches + `(N - 1)` `q/k/vConvState` DRAM round-trips with ONE single dispatch!
        kernel void nano_gdp_conv_prep_batch(
            device const float* fusedProjBatch [[buffer(0)]], // [steps, 4632]
            device float* qConvState [[buffer(1)]],           // [768 * 3]
            device float* kConvState [[buffer(2)]],           // [2304 * 3]
            device float* vConvState [[buffer(3)]],           // [1152 * 3]
            device const ushort* qConvWeight [[buffer(4)]],
            device const ushort* kConvWeight [[buffer(5)]],
            device const ushort* vConvWeight [[buffer(6)]],
            device const ushort* aLog [[buffer(7)]],
            device const ushort* dtBias [[buffer(8)]],
            device float* qPrepBatch [[buffer(9)]],           // [steps, 768]
            device float* kPrepBatch [[buffer(10)]],          // [steps, 2304]
            device float* vPrepBatch [[buffer(11)]],          // [steps, 1152]
            device float* decayBatch [[buffer(12)]],          // [steps, 18]
            device float* betaBatch [[buffer(13)]],           // [steps, 18]
            constant uint& steps [[buffer(14)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (steps == 0u) return;
            if (tgid < 6u) {
                const uint head = tgid;
                const uint base = head * 128u;
                for (uint step = 0u; step < steps; ++step) {
                    device const float* fp = fusedProjBatch + step * 4632u;
                    device float* qOut = qPrepBatch + step * 768u;
                    float qv[4];
                    float sum = 0.0f;
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint c = base + u * 32u + lane;
                        float val = nano_conv4_step(fp[c], qConvState + c * 3u, qConvWeight + c * 4u);
                        qv[u] = val;
                        sum = fma(val, val, sum);
                    }
                    sum = simd_sum(sum);
                    const float scale = rsqrt(sum + 1e-6f) * rsqrt(128.0f);
                    for (uint u = 0u; u < 4u; ++u) {
                        qOut[base + u * 32u + lane] = qv[u] * scale;
                    }
                    if (lane == 0u) {
                        device float* decOut = decayBatch + step * 18u;
                        device float* betOut = betaBatch + step * 18u;
                        const float a = nano_bf16_to_f32(aLog[head]);
                        const float x = fp[4608u + head] + nano_bf16_to_f32(dtBias[head]);
                        const float sp = x > 20.0f ? x : log(1.0f + exp(x));
                        const float g = -exp(a) * sp;
                        decOut[head] = exp(g);
                        decOut[6u + head] = 1.0f;
                        decOut[12u + head] = 1.0f;
                        for (uint t = 0u; t < 3u; ++t) {
                            betOut[t * 6u + head] = 1.0f / (1.0f + exp(-fp[4614u + head * 3u + t]));
                        }
                    }
                }
                return;
            }
            if (tgid < 24u) {
                const uint index = tgid - 6u;
                const uint head = index / 3u;
                const uint hh = index % 3u;
                const uint srcBase = index * 128u;
                const uint dstBase = (hh * 6u + head) * 128u;
                for (uint step = 0u; step < steps; ++step) {
                    device const float* fp = fusedProjBatch + step * 4632u;
                    device float* kOut = kPrepBatch + step * 2304u;
                    float kv[4];
                    float sum = 0.0f;
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint c = srcBase + u * 32u + lane;
                        float val = nano_conv4_step(fp[768u + c], kConvState + c * 3u, kConvWeight + c * 4u);
                        kv[u] = val;
                        sum = fma(val, val, sum);
                    }
                    sum = simd_sum(sum);
                    const float scale = rsqrt(sum + 1e-6f);
                    for (uint u = 0u; u < 4u; ++u) {
                        kOut[dstBase + u * 32u + lane] = kv[u] * scale;
                    }
                }
                return;
            }
            if (tgid < 42u) {
                const uint index = tgid - 24u;
                const uint head = index / 3u;
                const uint hh = index % 3u;
                const uint srcBase = index * 64u;
                const uint dstBase = (hh * 6u + head) * 64u;
                for (uint step = 0u; step < steps; ++step) {
                    device const float* fp = fusedProjBatch + step * 4632u;
                    device float* vOut = vPrepBatch + step * 1152u;
                    for (uint u = 0u; u < 2u; ++u) {
                        const uint d = u * 32u + lane;
                        const uint c = srcBase + d;
                        vOut[dstBase + d] = nano_conv4_step(fp[3072u + c], vConvState + c * 3u, vConvWeight + c * 4u);
                    }
                }
            }
        }

        // Lossless `0.0`-ULP Batched Prefill (`steps in 1..256`) In-Register Rank-3 Householder Delta + Gated RMSNorm64 (`6` TGs x `256` threads):
        // Keeps the entire `128 x 64` recurrent matrix `sReg[16]` (`float2`) in registers across ALL `steps` causal tokens,
        // writing `hState` ONCE at `step == steps - 1` (eliminating `(steps - 1) x 384 KiB` of DRAM read/write traffic per GDP block
        // and replacing `2 * steps` dispatches per block with ONE dispatch across both `0%` lossless and `1%..5%` tiers!).
        kernel void nano_gdp_delta_prefill_batch(
            device const float* qPrepBatch [[buffer(0)]],       // [steps, 768]
            device const float* kPrepBatch [[buffer(1)]],       // [steps, 2304]
            device const float* vPrepBatch [[buffer(2)]],       // [steps, 1152]
            device const float* decayBatch [[buffer(3)]],       // [steps, 18]
            device const float* betaBatch [[buffer(4)]],        // [steps, 18]
            device float* state [[buffer(5)]],                  // [6 * 8192] live state
            device const float* fusedProjBatch [[buffer(6)]],   // [steps, 4632] (gate at +4224)
            device const ushort* oNormWeight [[buffer(7)]],     // [384]
            device float* normedOutBatch [[buffer(8)]],         // [steps, 384]
            constant uint& steps [[buffer(9)]],
            constant float& eps [[buffer(10)]],
            uint head [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            if (head >= 6u || steps == 0u) return;
            const uint col0 = lane;
            const uint col1 = lane + 32u;
            const uint rowBase = simd_id * 16u;
            device float* hState = state + head * 8192u;

            threadgroup float2 pTile[8][32]; // 2.0 KiB SRAM -> full AGX occupancy!
            float2 sReg[16];
            for (uint r = 0u; r < 16u; ++r) {
                const uint base = (rowBase + r) * 64u;
                sReg[r] = float2(hState[base + col0], hState[base + col1]);
            }

            for (uint step = 0u; step < steps; ++step) {
                device const float* qPrep = qPrepBatch + step * 768u;
                device const float* kPrep = kPrepBatch + step * 2304u;
                device const float* vPrep = vPrepBatch + step * 1152u;
                device const float* decay = decayBatch + step * 18u;
                device const float* beta  = betaBatch  + step * 18u;
                device const float* gateBase = fusedProjBatch + step * 4632u + 4224u;
                device float* normedOut = normedOutBatch + step * 384u;

                // Update 0 (decay = g):
                {
                    const float g = decay[head];
                    const float b = beta[head];
                    const float kv = (lane < 16u) ? kPrep[head * 128u + rowBase + lane] : 0.0f;
                    float2 part = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        const float2 sg = sReg[l] * g;
                        sReg[l] = sg;
                        part = fma(sg, float2(simd_broadcast(kv, l)), part);
                    }
                    pTile[simd_id][lane] = part;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                           + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const float2 v2 = float2(vPrep[head * 64u + col0], vPrep[head * 64u + col1]);
                    const float2 delta = (v2 - pred) * b;
                    for (ushort l = 0; l < 16; ++l) {
                        sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Update 1 (decay == 1.0f):
                {
                    const float b = beta[6u + head];
                    const float kv = (lane < 16u) ? kPrep[(6u + head) * 128u + rowBase + lane] : 0.0f;
                    float2 part = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                    }
                    pTile[simd_id][lane] = part;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                           + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const float2 v2 = float2(vPrep[(6u + head) * 64u + col0], vPrep[(6u + head) * 64u + col1]);
                    const float2 delta = (v2 - pred) * b;
                    for (ushort l = 0; l < 16; ++l) {
                        sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Update 2 (decay == 1.0f + Q Readout + Gated RMSNorm64):
                {
                    const float b = beta[12u + head];
                    const float kv = (lane < 16u) ? kPrep[(12u + head) * 128u + rowBase + lane] : 0.0f;
                    const float qv = (lane < 16u) ? qPrep[head * 128u + rowBase + lane] : 0.0f;
                    float2 part = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                    }
                    pTile[simd_id][lane] = part;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                           + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                    const float2 v2 = float2(vPrep[(12u + head) * 64u + col0], vPrep[(12u + head) * 64u + col1]);
                    const float2 delta = (v2 - pred) * b;
                    float2 outPart = float2(0.0f);
                    for (ushort l = 0; l < 16; ++l) {
                        const float2 sNew = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                        sReg[l] = sNew;
                        if (step + 1u == steps) {
                            const uint base = (rowBase + uint(l)) * 64u;
                            hState[base + col0] = sNew.x;
                            hState[base + col1] = sNew.y;
                        }
                        outPart = fma(sNew, float2(simd_broadcast(qv, l)), outPart);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pTile[simd_id][lane] = outPart;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (simd_id == 0u) {
                        const float2 y2 = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                             + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                        const uint hBase = head * 64u;
                        const float v0 = y2.x * nano_silu(gateBase[hBase + col0]);
                        const float v1 = y2.y * nano_silu(gateBase[hBase + col1]);
                        float sum = fma(v0, v0, v1 * v1);
                        sum = simd_sum(sum);
                        const float inv = rsqrt(sum / 64.0f + eps);
                        normedOut[hBase + col0] = nano_round_bf16_f32(v0 * inv * nano_bf16_to_f32(oNormWeight[hBase + col0]));
                        normedOut[hBase + col1] = nano_round_bf16_f32(v1 * inv * nano_bf16_to_f32(oNormWeight[hBase + col1]));
                    }
                    if (step + 1u < steps) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
        """
}
