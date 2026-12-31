import Darwin
import Foundation
import Metal
import MetalBackendV2
import Package

/// Dedicated Metal 3.1 compute pipelines and host-side state for:
/// 1. **`65,536`-Token Wired `q8` DSA Indexer** (`V2-M1.3` / `V2-M2.3`):
///    - `LayerNorm128` + symmetric `q8` (`Int8[128] + Float32 scale` = `132 B/row`) key append into
///      `stateAndKVBuffer + indexerPoolOffset` on every committed token.
///    - `LayerNorm3072` + `wq_b [512, 3072]` (`4` heads x `128`) + `weights_proj [4, 3072] * (1 / sqrt(512))`
///      scoring across up to `65,536` wired `q8` keys per session when `tokenLength > 2,048` (`0` DCP ring ops!).
/// 2. **Block-40 Eagle `Tree-MTP v3` Multi-Token Speculative Drafting** (`V2-M4.1` / `V2-M4.2` / `V2-M4.3`):
///    - Exact `4` ring operations per hop (`mtp_linear`, fused `[3840, M]` `attn + routedLatent`, `[3072, M]` `moeOut`,
///      and shortlist top-8 + LSE gather).
///    - Batched Hop-1 Eagle catch-up over `1...4` committed `(acceptedToken, targetFinalHidden[3072])` pairs/session,
///      writing `676 B` rows into `V2SlidingSinkMTPKV` (`64` sink + `192` circular slots) and `5` ancestor-masked
///      speculative scratch slots (`256..<261`) with **`0` rollback copies** and **`0` NVMe reads** (`512/512` MTP
///      experts permanently pinned in `expertArenaBuffer`).
/// 3. **`Profile 0` (`100%` Lossless `MXFP4`) Cold-Expert Streamer & `2,048`-Token `V2QualityGate` Evaluator** (`V2-M3.3` / `V2-M4.4`).
internal final class V2TreeMTPPipelines: @unchecked Sendable {
    let rmsNormBF16PSO: MTLComputePipelineState
    let copyDualRmsNormPSO: MTLComputePipelineState
    let addRmsNormPSO: MTLComputePipelineState
    let eagleInputSlicePSO: MTLComputePipelineState
    let residualAddBF16PSO: MTLComputePipelineState
    let layerNormBF16PSO: MTLComputePipelineState
    let packQ8IndexerRowsPSO: MTLComputePipelineState
    let scoreQ8IndexerPagesPSO: MTLComputePipelineState
    let mtpPackKVAndIdxRowsPSO: MTLComputePipelineState
    let mtpSlidingSparseMQAPSO: MTLComputePipelineState
    let shortlistActiveScorePSO: MTLComputePipelineState
    let compactSelectedTreeKVRowsPSO: MTLComputePipelineState

    static let mslSource: String = """
    // 1. Standard single-vector RMSNorm (`eps = 1e-5`) for Block-40 Eagle MTP (`mtp_norm_e`, `mtp_norm_h`,
    //    `attention_norm`, `ffn_norm`, `shortcut_moe_pre_norm`, `mtp_norm`).
    struct V2MTPRMSNormParams {
        uint cols;
        uint batchM;
        float eps;
    };

    kernel void v2_mtp_rmsnorm_bf16(
        device const ushort*          xBF16    [[buffer(0)]], // [M, cols]
        device const ushort*          wBF16    [[buffer(1)]], // [cols]
        device ushort*                yBF16    [[buffer(2)]], // [M, cols]
        constant V2MTPRMSNormParams&  p        [[buffer(3)]],
        uint m    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]],
        uint nSg [[simdgroups_per_threadgroup]]
    ) {
        if (m >= p.batchM) return;
        const uint nThreads = nSg << 5u;
        threadgroup float tg_partial[8];
        device const ushort* xRow = xBF16 + ulong(m) * ulong(p.cols);
        device ushort*       yRow = yBF16 + ulong(m) * ulong(p.cols);
        float sumSq = 0.0f;
        for (uint c = tid; c < p.cols; c += nThreads) {
            const float v = v2_bf16_to_f32(xRow[c]);
            sumSq = fma(v, v, sumSq);
        }
        const float sg = simd_sum(sumSq);
        if (laneId == 0u) tg_partial[simdId] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = 0.0f;
        for (uint s = 0u; s < nSg; ++s) totalSq += tg_partial[s];
        const float inv = rsqrt(totalSq / float(p.cols) + p.eps);
        for (uint c = tid; c < p.cols; c += nThreads) {
            const float v = v2_bf16_to_f32(xRow[c]);
            const float w = v2_bf16_to_f32(wBF16[c]);
            yRow[c] = v2_f32_to_bf16_rne(v * inv * w);
        }
    }

    struct V2MTPFusedNormParams {
        uint cols;
        uint batchM;
        float eps;
    };

    kernel void v2_mtp_copy_dual_rmsnorm_bf16(
        device const ushort*                 xRing    [[buffer(0)]],
        device const ushort*                 wSc      [[buffer(1)]],
        device const ushort*                 wAttn    [[buffer(2)]],
        device ushort*                       h0Out    [[buffer(3)]],
        device ushort*                       xScOut   [[buffer(4)]],
        device ushort*                       xAttnOut [[buffer(5)]],
        constant V2MTPFusedNormParams&       p        [[buffer(6)]],
        uint m    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]],
        uint nSg [[simdgroups_per_threadgroup]]
    ) {
        if (m >= p.batchM) return;
        const uint nThreads = nSg << 5u;
        threadgroup float tg_partial[8];
        device const ushort* xRow = xRing + ulong(m) * ulong(p.cols);
        device ushort* hRow = h0Out + ulong(m) * ulong(p.cols);
        device ushort* sRow = xScOut + ulong(m) * ulong(p.cols);
        device ushort* aRow = xAttnOut + ulong(m) * ulong(p.cols);
        float sumSq = 0.0f;
        for (uint c = tid; c < p.cols; c += nThreads) {
            const ushort b = xRow[c];
            hRow[c] = b;
            const float v = v2_bf16_to_f32(b);
            sumSq = fma(v, v, sumSq);
        }
        const float sg = simd_sum(sumSq);
        if (laneId == 0u) tg_partial[simdId] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = 0.0f;
        for (uint s = 0u; s < nSg; ++s) totalSq += tg_partial[s];
        const float inv = rsqrt(totalSq / float(p.cols) + p.eps);
        for (uint c = tid; c < p.cols; c += nThreads) {
            const float v = v2_bf16_to_f32(xRow[c]);
            const float ws = v2_bf16_to_f32(wSc[c]);
            const float wa = v2_bf16_to_f32(wAttn[c]);
            sRow[c] = v2_f32_to_bf16_rne(v * inv * ws);
            aRow[c] = v2_f32_to_bf16_rne(v * inv * wa);
        }
    }

    kernel void v2_mtp_add_rmsnorm_bf16(
        device const ushort*                 aBF16    [[buffer(0)]],
        device const ushort*                 bBF16    [[buffer(1)]],
        device const ushort*                 wBF16    [[buffer(2)]],
        device ushort*                       addOut   [[buffer(3)]],
        device ushort*                       normOut  [[buffer(4)]],
        constant V2MTPFusedNormParams&       p        [[buffer(5)]],
        uint m    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]],
        uint nSg [[simdgroups_per_threadgroup]]
    ) {
        if (m >= p.batchM) return;
        const uint nThreads = nSg << 5u;
        threadgroup float tg_partial[8];
        device const ushort* aRow = aBF16 + ulong(m) * ulong(p.cols);
        device const ushort* bRow = bBF16 + ulong(m) * ulong(p.cols);
        device ushort* addRow = addOut + ulong(m) * ulong(p.cols);
        device ushort* normRow = normOut + ulong(m) * ulong(p.cols);
        float sumSq = 0.0f;
        for (uint c = tid; c < p.cols; c += nThreads) {
            const ushort h = v2_f32_to_bf16_rne(v2_bf16_to_f32(aRow[c]) + v2_bf16_to_f32(bRow[c]));
            addRow[c] = h;
            const float v = v2_bf16_to_f32(h);
            sumSq = fma(v, v, sumSq);
        }
        const float sg = simd_sum(sumSq);
        if (laneId == 0u) tg_partial[simdId] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = 0.0f;
        for (uint s = 0u; s < nSg; ++s) totalSq += tg_partial[s];
        const float inv = rsqrt(totalSq / float(p.cols) + p.eps);
        for (uint c = tid; c < p.cols; c += nThreads) {
            const ushort h = v2_f32_to_bf16_rne(v2_bf16_to_f32(aRow[c]) + v2_bf16_to_f32(bRow[c]));
            const float v = v2_bf16_to_f32(h);
            const float w = v2_bf16_to_f32(wBF16[c]);
            normRow[c] = v2_f32_to_bf16_rne(v * inv * w);
        }
    }

    // 2. Eagle Dual-RMSNorm + Rank-Column Slice (`[M, 1536]`):
    //    `concat(normE(emb [3072]), normH(hid [3072]))` has `6144` columns;
    //    rank 0 slices `normE[0..<1536]`, rank 1 slices `normE[1536..<3072]`,
    //    rank 2 slices `normH[0..<1536]`, rank 3 slices `normH[1536..<3072]`!
    struct V2EagleSliceParams {
        uint batchM;
        uint rankIndex; // 0..3
        float eps;
    };

    kernel void v2_mtp_eagle_norm_slice1536_bf16(
        device const ushort*          embBF16    [[buffer(0)]], // [M, 3072]
        device const ushort*          hidBF16    [[buffer(1)]], // [M, 3072]
        device const ushort*          normEW     [[buffer(2)]], // [3072]
        device const ushort*          normHW     [[buffer(3)]], // [3072]
        device ushort*                sliceOut   [[buffer(4)]], // [M, 1536]
        constant V2EagleSliceParams&  p          [[buffer(5)]],
        uint m    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]],
        uint nSg [[simdgroups_per_threadgroup]]
    ) {
        if (m >= p.batchM) return;
        const uint nThreads = nSg << 5u;
        threadgroup float tg_partial[8];
        const bool useHidden = (p.rankIndex >= 2u);
        const uint colBase = (p.rankIndex & 1u) * 1536u;
        device const ushort* srcRow = (useHidden ? hidBF16 : embBF16) + ulong(m) * 3072ul;
        device const ushort* normW  = useHidden ? normHW : normEW;

        float sumSq = 0.0f;
        for (uint c = tid; c < 3072u; c += nThreads) {
            const float v = v2_bf16_to_f32(srcRow[c]);
            sumSq = fma(v, v, sumSq);
        }
        const float sg = simd_sum(sumSq);
        if (laneId == 0u) tg_partial[simdId] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = 0.0f;
        for (uint s = 0u; s < nSg; ++s) totalSq += tg_partial[s];
        const float inv = rsqrt(totalSq * (1.0f / 3072.0f) + p.eps);

        device ushort* dstRow = sliceOut + ulong(m) * 1536ul;
        for (uint c = tid; c < 1536u; c += nThreads) {
            const uint gCol = colBase + c;
            const float v = v2_bf16_to_f32(srcRow[gCol]);
            const float w = v2_bf16_to_f32(normW[gCol]);
            dstRow[c] = v2_f32_to_bf16_rne(v * inv * w);
        }
    }

    // 3. Elementwise BF16 residual add (`dst[i] = bf16(dst[i] + src[i])` or `out[i] = bf16(a[i] + b[i])`)
    kernel void v2_mtp_residual_add_bf16(
        device const ushort* aBF16 [[buffer(0)]],
        device const ushort* bBF16 [[buffer(1)]],
        device ushort*       yBF16 [[buffer(2)]],
        constant uint&       count [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < count) {
            const float sum = v2_bf16_to_f32(aBF16[gid]) + v2_bf16_to_f32(bBF16[gid]);
            yBF16[gid] = v2_f32_to_bf16_rne(sum);
        }
    }

    // 4. Exact BF16 LayerNorm (`128`-dim `k_norm` & `3072`-dim `q_input_norm`, `eps = 1e-6`, BF16-rounded output)
    struct V2AuxLayerNormParams {
        uint cols;
        uint batchM;
        float eps;
    };

    kernel void v2_aux_layernorm_bf16(
        device const ushort*            xBF16 [[buffer(0)]], // [M, cols]
        device const ushort*            wBF16 [[buffer(1)]], // [cols]
        device const ushort*            bBF16 [[buffer(2)]], // [cols]
        device ushort*                  yBF16 [[buffer(3)]], // [M, cols]
        constant V2AuxLayerNormParams&  p     [[buffer(4)]],
        uint m    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]],
        uint nSg [[simdgroups_per_threadgroup]]
    ) {
        if (m >= p.batchM) return;
        const uint nThreads = nSg << 5u;
        threadgroup float tg_partial[8];
        device const ushort* xRow = xBF16 + ulong(m) * ulong(p.cols);
        device ushort*       yRow = yBF16 + ulong(m) * ulong(p.cols);

        float sum = 0.0f;
        for (uint c = tid; c < p.cols; c += nThreads) sum += v2_bf16_to_f32(xRow[c]);
        const float sg = simd_sum(sum);
        if (laneId == 0u) tg_partial[simdId] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint s = 0u; s < nSg; ++s) total += tg_partial[s];
        const float mean = total / float(p.cols);

        float varSum = 0.0f;
        for (uint c = tid; c < p.cols; c += nThreads) {
            const float d = v2_bf16_to_f32(xRow[c]) - mean;
            varSum = fma(d, d, varSum);
        }
        const float vg = simd_sum(varSum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (laneId == 0u) tg_partial[simdId] = vg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalVar = 0.0f;
        for (uint s = 0u; s < nSg; ++s) totalVar += tg_partial[s];
        const float invStd = rsqrt(totalVar / float(p.cols) + p.eps);

        for (uint c = tid; c < p.cols; c += nThreads) {
            const float normVal = (v2_bf16_to_f32(xRow[c]) - mean) * invStd;
            const float w = v2_bf16_to_f32(wBF16[c]);
            const float b = v2_bf16_to_f32(bBF16[c]);
            yRow[c] = v2_f32_to_bf16_rne(fma(normVal, w, b));
        }
    }

    // 5. Quantize `[count, 128]` post-`k_norm` BF16 DSA Indexer keys into wired `132 B` `q8` rows
    //    (`Int8[128] + Float32 scale` at `indexerPool + (sparseOrdinal * 65536 + dstSlot) * 132`).
    struct V2IndexerPackParams {
        uint rowCount;
        uint sparseOrdinal;
    };

    kernel void v2_aux_pack_q8_indexer_rows(
        device const ushort*          kNormBF16   [[buffer(0)]], // [M, 128]
        device const uint*            srcNodeRows [[buffer(1)]], // [rowCount] index into kNormBF16
        device const uint*            dstIdxSlots [[buffer(2)]], // [rowCount] slot in 0..<65536 (0xFFFFFFFF = skip)
        device uchar*                 indexerPool [[buffer(3)]], // stateAndKVBuffer + indexerPoolOffset
        constant V2IndexerPackParams& p           [[buffer(4)]],
        uint rowIdx [[threadgroup_position_in_grid]],
        uint lane   [[thread_index_in_threadgroup]] // 0..31 (4 elems/lane = 128)
    ) {
        if (rowIdx >= p.rowCount || lane >= 32u) return;
        const uint dstSlot = dstIdxSlots[rowIdx];
        if (dstSlot >= 65536u) return;
        const uint srcRow = srcNodeRows[rowIdx];
        device const ushort* src = kNormBF16 + ulong(srcRow) * 128ul;

        float vals[4];
        float localMax = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            const float v = v2_bf16_to_f32(src[lane * 4u + j]);
            vals[j] = v;
            localMax = fmax(localMax, fabs(v));
        }
        const float maxAbs = simd_max(localMax);
        const float scale  = (maxAbs > 0.0f) ? (maxAbs * (1.0f / 127.0f)) : 0.0f;
        const float inv    = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        device uchar* dst = indexerPool + (ulong(p.sparseOrdinal) * 65536ul + ulong(dstSlot)) * 132ul;
        device char* dstQs = (device char*)dst;
        for (uint j = 0u; j < 4u; ++j) {
            const float qf = (scale > 0.0f) ? clamp(rint(vals[j] * inv), -127.0f, 127.0f) : 0.0f;
            dstQs[lane * 4u + j] = char(int(qf));
        }
        if (lane == 0u) {
            *(device float*)(dst + 128ul) = scale;
        }
    }

    // 6. Score wired `65,536`-token `q8` DSA Indexer keys across a session's logical page table (`> 2,048` context):
    //    `score(t) = sum_{h=0..3} (w_proj[h] * (1 / sqrt(512))) * dot(q_idx[h, 0..127], k_idx[t, 0..127])`.
    struct V2IndexerScoreParams {
        uint pageCount;
        uint totalTokens;
        uint sparseOrdinal;
        float weightScale; // 1 / sqrt(512) = 0.04419417382f
    };

    kernel void v2_aux_score_q8_indexer_pages(
        device const ushort*           qIdxBF16       [[buffer(0)]], // [512] (`4` heads x `128`)
        device const ushort*           wProjBF16      [[buffer(1)]], // [4]
        device const uint*             pageIdxBlocks  [[buffer(2)]], // [pageCount] `indexerBaseSlot` in 0..<1024
        device const uchar*            indexerPool    [[buffer(3)]], // stateAndKVBuffer + indexerPoolOffset
        device float*                  scoresOut      [[buffer(4)]], // [totalTokens]
        constant V2IndexerScoreParams& p              [[buffer(5)]],
        uint tgid   [[threadgroup_position_in_grid]],
        uint simdId [[simdgroup_index_in_threadgroup]], // 0..3 -> 4 keys/TG
        uint lane   [[thread_index_in_simdgroup]]       // 0..31 -> 4 dims/lane = 128 dims
    ) {
        const uint tokPos = tgid * 4u + simdId;
        if (tokPos >= p.totalTokens) return;
        const uint pageIdx = tokPos >> 6u;
        const uint offInPg = tokPos & 63u;
        if (pageIdx >= p.pageCount) {
            if (lane == 0u) scoresOut[tokPos] = -INFINITY;
            return;
        }
        const uint idxBlock = pageIdxBlocks[pageIdx];
        const uint physSlot = idxBlock * 64u + offInPg;
        device const uchar* rowRaw = indexerPool + (ulong(p.sparseOrdinal) * 65536ul + ulong(physSlot)) * 132ul;
        device const char*  kQs    = (device const char*)rowRaw;
        const float kScale = *(device const float*)(rowRaw + 128ul);

        const float k0 = float(kQs[lane]) * kScale;
        const float k1 = float(kQs[lane + 32u]) * kScale;
        const float k2 = float(kQs[lane + 64u]) * kScale;
        const float k3 = float(kQs[lane + 96u]) * kScale;

        float total = 0.0f;
        for (uint h = 0u; h < 4u; ++h) {
            device const ushort* qH = qIdxBF16 + h * 128u;
            float dotVal = v2_bf16_to_f32(qH[lane]) * k0;
            dotVal = fma(v2_bf16_to_f32(qH[lane + 32u]), k1, dotVal);
            dotVal = fma(v2_bf16_to_f32(qH[lane + 64u]), k2, dotVal);
            dotVal = fma(v2_bf16_to_f32(qH[lane + 96u]), k3, dotVal);
            dotVal = simd_sum(dotVal);
            const float wh = v2_bf16_to_f32(wProjBF16[h]) * p.weightScale;
            total = fma(wh, dotVal, total);
        }
        if (lane == 0u) {
            scoresOut[tokPos] = total;
        }
    }

    // 7. Compact accepted tree nodes (`[0] + acceptedNodes`) from per-wave `[S, V, 256]` `K`/`V` BF16 scratch
    //    into `tier1KVPool` (`544 B/row`) across all 8 sparse layers in a single GPU pass!
    struct V2CompactTreeKVParams {
        uint rowCount; // sum_s (A_s) across sessions in wave
    };

    kernel void v2_aux_compact_selected_tree_kv_rows(
        device const ushort*                 kBF16       [[buffer(0)]], // [M_wave, 256]
        device const ushort*                 vBF16       [[buffer(1)]], // [M_wave, 256]
        device const uint*                   srcTreeRows [[buffer(2)]], // [rowCount] index into [0..<M_wave]
        device const uint*                   dstPhysRows [[buffer(3)]], // [rowCount] physical row in tier1KVPool
        device uchar*                        tier1KVPool [[buffer(4)]], // stateAndKVBuffer + tier1KVPoolOffset
        constant V2CompactTreeKVParams&      p           [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = gCombo 0..7, y = item 0..<rowCount
        uint  lane [[thread_index_in_threadgroup]]   // 0..31
    ) {
        const uint gCombo = tgid.x;
        const uint item   = tgid.y;
        if (gCombo >= 8u || item >= p.rowCount || lane >= 32u) return;
        const uint physRow = dstPhysRows[item];
        if (physRow == 0xFFFFFFFFu) return;
        const uint srcRow = srcTreeRows[item];

        const bool isV = (gCombo >= 4u);
        const uint g   = gCombo & 3u;
        device const ushort* srcVec = (isV ? vBF16 : kBF16) + ulong(srcRow) * 256ul + ulong(g) * 64ul;
        const float a = v2_bf16_to_f32(srcVec[lane * 2u + 0u]);
        const float b = v2_bf16_to_f32(srcVec[lane * 2u + 1u]);

        const float lo = simd_min(fmin(a, b));
        const float hi = simd_max(fmax(a, b));
        const ushort biasBits  = v2_f32_to_bf16_rne(lo);
        const float  biasF     = v2_bf16_to_f32(biasBits);
        const ushort scaleBits = (hi > biasF) ? v2_f32_to_bf16_rne((hi - biasF) * (1.0f / 255.0f)) : 0u;
        const float  scaleF    = v2_bf16_to_f32(scaleBits);
        const float  invScale  = (scaleF > 0.0f) ? (1.0f / scaleF) : 0.0f;

        const uchar qa = (scaleF > 0.0f) ? uchar(clamp(rint((a - biasF) * invScale), 0.0f, 255.0f)) : 0u;
        const uchar qb = (scaleF > 0.0f) ? uchar(clamp(rint((b - biasF) * invScale), 0.0f, 255.0f)) : 0u;

        device uchar* dstGrp = tier1KVPool + ulong(physRow) * 544ul + (isV ? 272ul : 0ul) + ulong(g) * 68ul;
        dstGrp[lane * 2u + 0u] = qa;
        dstGrp[lane * 2u + 1u] = qb;
        if (lane == 0u) {
            *(device uint*)(dstGrp + 64u) = uint(scaleBits) | (uint(biasBits) << 16u);
        }
    }

    // 8. Pack Block-40 Eagle MTP `676 B` rows (`544 B` `q8Group64` K/V + `132 B` `q8` Indexer key) directly into
    //    `mtpKVPool` (`stateAndKVBuffer + mtpKVPoolOffset`, `261` slots/session * `676 B`).
    kernel void v2_mtp_pack_kv_and_indexer_rows(
        device const ushort* kBF16     [[buffer(0)]], // [M_hop, 256]
        device const ushort* vBF16     [[buffer(1)]], // [M_hop, 256]
        device const ushort* kIdxBF16  [[buffer(2)]], // [M_hop, 128]
        device const uint*   dstSlots  [[buffer(3)]], // [M_hop] absolute slot `sessionID * 261 + slotInSession`
        device uchar*        mtpKVPool [[buffer(4)]], // stateAndKVBuffer + mtpKVPoolOffset
        constant uint&       batchM    [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = part in 0..8 (0..7 K/V groups, 8 = Indexer), y = m in 0..<M_hop
        uint  lane [[thread_index_in_threadgroup]]   // 0..31
    ) {
        const uint part = tgid.x;
        const uint m    = tgid.y;
        if (part >= 9u || m >= batchM || lane >= 32u) return;
        const uint absSlot = dstSlots[m];
        if (absSlot == 0xFFFFFFFFu) return;
        device uchar* slotPtr = mtpKVPool + ulong(absSlot) * 676ul;

        if (part < 8u) {
            const bool isV = (part >= 4u);
            const uint g   = part & 3u;
            device const ushort* srcVec = (isV ? vBF16 : kBF16) + ulong(m) * 256ul + ulong(g) * 64ul;
            const float a = v2_bf16_to_f32(srcVec[lane * 2u + 0u]);
            const float b = v2_bf16_to_f32(srcVec[lane * 2u + 1u]);
            const float lo = simd_min(fmin(a, b));
            const float hi = simd_max(fmax(a, b));
            const ushort biasBits  = v2_f32_to_bf16_rne(lo);
            const float  biasF     = v2_bf16_to_f32(biasBits);
            const ushort scaleBits = (hi > biasF) ? v2_f32_to_bf16_rne((hi - biasF) * (1.0f / 255.0f)) : 0u;
            const float  scaleF    = v2_bf16_to_f32(scaleBits);
            const float  invScale  = (scaleF > 0.0f) ? (1.0f / scaleF) : 0.0f;
            const uchar qa = (scaleF > 0.0f) ? uchar(clamp(rint((a - biasF) * invScale), 0.0f, 255.0f)) : 0u;
            const uchar qb = (scaleF > 0.0f) ? uchar(clamp(rint((b - biasF) * invScale), 0.0f, 255.0f)) : 0u;
            device uchar* dstGrp = slotPtr + (isV ? 272ul : 0ul) + ulong(g) * 68ul;
            dstGrp[lane * 2u + 0u] = qa;
            dstGrp[lane * 2u + 1u] = qb;
            if (lane == 0u) {
                *(device uint*)(dstGrp + 64u) = uint(scaleBits) | (uint(biasBits) << 16u);
            }
        } else {
            device const ushort* srcIdx = kIdxBF16 + ulong(m) * 128ul;
            float vals[4];
            float localMax = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const float v = v2_bf16_to_f32(srcIdx[lane * 4u + j]);
                vals[j] = v;
                localMax = fmax(localMax, fabs(v));
            }
            const float maxAbs = simd_max(localMax);
            const float scale  = (maxAbs > 0.0f) ? (maxAbs * (1.0f / 127.0f)) : 0.0f;
            const float inv    = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            device uchar* dstIdx = slotPtr + 544ul;
            device char* dstQs = (device char*)dstIdx;
            for (uint j = 0u; j < 4u; ++j) {
                const float qf = (scale > 0.0f) ? clamp(rint(vals[j] * inv), -127.0f, 127.0f) : 0.0f;
                dstQs[lane * 4u + j] = char(int(qf));
            }
            if (lane == 0u) {
                *(device float*)(dstIdx + 128ul) = scale;
            }
        }
    }

    // 9. Block-40 Eagle MTP Sliding-Sink + Ancestor-Scratch NoPE Sparse MQA (`<= 261` keys/row -> single-pass exact FlashAttention!):
    //    Each row `m in 0..<M_hop` has an explicit list `visibleSlots[m * 264 + 0..<visibleCounts[m]]` of absolute
    //    `676 B` slots inside `mtpKVPool` (covering all committed sliding-sink slots visible at `m`'s causal position,
    //    including earlier catch-up rows in Hop 1 and exact ancestor scratch slots `256..<261` in Hops `2..K`, plus `m` itself!).
    struct V2MTPSparseMQAParams {
        uint  batchM;
        uint  maxVisibleSlots; // 264
        float scale;           // 1 / sqrt(256) = 0.0625f
    };

    kernel void v2_mtp_sliding_sparse_mqa_q8(
        device const ushort*               qBF16         [[buffer(0)]], // [M_hop, 4, 256]
        device const uchar*                mtpKVPool     [[buffer(1)]], // [16 * 261, 676]
        device const uint*                 visibleSlots  [[buffer(2)]], // [M_hop, maxVisibleSlots]
        device const uint*                 visibleCounts [[buffer(3)]], // [M_hop]
        device ushort*                     attnOutBF16   [[buffer(4)]], // [M_hop, 4, 256]
        constant V2MTPSparseMQAParams&     p             [[buffer(5)]],
        uint2 tgid   [[threadgroup_position_in_grid]], // x = head 0..3, y = m 0..<M_hop
        uint  lane   [[thread_index_in_threadgroup]]   // 0..31 (8 dims/lane = 256 dims)
    ) {
        const uint h = tgid.x;
        const uint m = tgid.y;
        if (h >= 4u || m >= p.batchM || lane >= 32u) return;

        const uint d0 = lane << 3u; // 0, 8, ..., 248
        const uint g  = d0 >> 6u;   // 0..3 (Group-64 index)
        const uint inG = d0 & 63u;  // offset inside Group-64

        device const ulong* qPtr = (device const ulong*)(qBF16 + (ulong(m) * 4ul + ulong(h)) * 256ul + ulong(d0));
        const float4 qa = v2_bf16x4_to_f32(qPtr[0]);
        const float4 qb = v2_bf16x4_to_f32(qPtr[1]);

        const uint count = min(visibleCounts[m], p.maxVisibleSlots);
        device const uint* slotList = visibleSlots + ulong(m) * ulong(p.maxVisibleSlots);

        float maxLogit = -INFINITY;
        float sumExp   = 0.0f;
        float4 acc0    = float4(0.0f);
        float4 acc1    = float4(0.0f);

        for (uint i = 0u; i < count; ++i) {
            const uint absSlot = slotList[i];
            device const uchar* rawSlot = mtpKVPool + ulong(absSlot) * 676ul;

            device const uchar* kGrp = rawSlot + ulong(g) * 68ul;
            const uint kSB = *(device const uint*)(kGrp + 64u);
            const float ks = v2_bf16_to_f32(ushort(kSB & 0xFFFFu));
            const float kb = v2_bf16_to_f32(ushort((kSB >> 16u) & 0xFFFFu));
            const uchar4 kq0 = *(device const uchar4*)(kGrp + inG + 0u);
            const uchar4 kq1 = *(device const uchar4*)(kGrp + inG + 4u);
            const float4 ka = float4(kq0) * ks + kb;
            const float4 kbb = float4(kq1) * ks + kb;

            float dot8 = dot(qa, ka) + dot(qb, kbb);
            const float sc = simd_sum(dot8) * p.scale;

            device const uchar* vGrp = rawSlot + 272ul + ulong(g) * 68ul;
            const uint vSB = *(device const uint*)(vGrp + 64u);
            const float vs = v2_bf16_to_f32(ushort(vSB & 0xFFFFu));
            const float vb = v2_bf16_to_f32(ushort((vSB >> 16u) & 0xFFFFu));
            const uchar4 vq0 = *(device const uchar4*)(vGrp + inG + 0u);
            const uchar4 vq1 = *(device const uchar4*)(vGrp + inG + 4u);
            const float4 va = float4(vq0) * vs + vb;
            const float4 vbb = float4(vq1) * vs + vb;

            const float diff = maxLogit - sc;
            const float e = (maxLogit == -INFINITY) ? 0.0f : precise::exp(-fabs(diff));
            const float alpha = (diff >= 0.0f) ? 1.0f : e;
            const float beta  = (diff >= 0.0f) ? e : 1.0f;
            maxLogit = fmax(maxLogit, sc);
            sumExp = sumExp * alpha + beta;
            acc0 = acc0 * alpha + va * beta;
            acc1 = acc1 * alpha + vbb * beta;
        }

        const float invSum = 1.0f / fmax(sumExp, 1e-20f);
        const float4 out0 = acc0 * invSum;
        const float4 out1 = acc1 * invSum;
        device ushort* outPtr = attnOutBF16 + (ulong(m) * 4ul + ulong(h)) * 256ul + ulong(d0);
        outPtr[0] = v2_f32_to_bf16_rne(out0.x);
        outPtr[1] = v2_f32_to_bf16_rne(out0.y);
        outPtr[2] = v2_f32_to_bf16_rne(out0.z);
        outPtr[3] = v2_f32_to_bf16_rne(out0.w);
        outPtr[4] = v2_f32_to_bf16_rne(out1.x);
        outPtr[5] = v2_f32_to_bf16_rne(out1.y);
        outPtr[6] = v2_f32_to_bf16_rne(out1.z);
        outPtr[7] = v2_f32_to_bf16_rne(out1.w);
    }

    // 10. Scattered session-active vocabulary `Q8_G32` `lm_head` row scorer (`<= 512` extra active local rows/session
    //     outside the contiguous `12,288` / `4,096` shortlist prefix!).
    struct V2ShortlistActiveParams {
        uint activeRowCount;
        uint frontierCount;
    };

    kernel void v2_mtp_score_active_vocab_q8(
        device const char*                    lmHeadQs     [[buffer(0)]], // [65536, 3072]
        device const half*                    lmHeadScales [[buffer(1)]], // [65536, 96]
        device const uint*                    localRowIDs  [[buffer(2)]], // [activeRowCount] in 0..<65536
        device const ushort*                  hFrontier    [[buffer(3)]], // [frontierCount, 3072]
        device float*                         logitsOut    [[buffer(4)]], // [frontierCount, activeRowCount]
        constant V2ShortlistActiveParams&     p            [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = idx in 0..<activeRowCount, y = f in 0..<frontierCount
        uint  lane [[thread_index_in_threadgroup]]   // 0..31
    ) {
        const uint idx = tgid.x;
        const uint f   = tgid.y;
        if (idx >= p.activeRowCount || f >= p.frontierCount || lane >= 32u) return;
        const uint row = localRowIDs[idx];
        device const char*   qRow = lmHeadQs + ulong(row) * 3072ul;
        device const half*   sRow = lmHeadScales + ulong(row) * 96ul;
        device const ushort* xRow = hFrontier + ulong(f) * 3072ul;

        float acc = 0.0f;
        for (uint g = lane; g < 96u; g += 32u) {
            const float sc = float(sRow[g]);
            const uint c0 = g << 5u;
            float grpSum = 0.0f;
            for (uint j = 0u; j < 32u; j += 4u) {
                const float4 w4 = float4(*(device const char4*)(qRow + c0 + j));
                const float4 x4 = v2_bf16x4_to_f32(*(device const ulong*)(xRow + c0 + j));
                grpSum += dot(w4, x4);
            }
            acc = fma(grpSum, sc, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            logitsOut[ulong(f) * ulong(p.activeRowCount) + ulong(idx)] = acc;
        }
    }
    """

    init(device: MTLDevice) throws {
        let lib = try V2ShaderLibrary(device: device, extraSources: [Self.mslSource])
        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.library.makeFunction(name: name) else {
                throw NSError(
                    domain: "V2TreeMTPPipelines",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "missing Tree-MTP kernel \(name)"]
                )
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.rmsNormBF16PSO = try makePSO("v2_mtp_rmsnorm_bf16")
        self.copyDualRmsNormPSO = try makePSO("v2_mtp_copy_dual_rmsnorm_bf16")
        self.addRmsNormPSO = try makePSO("v2_mtp_add_rmsnorm_bf16")
        self.eagleInputSlicePSO = try makePSO("v2_mtp_eagle_norm_slice1536_bf16")
        self.residualAddBF16PSO = try makePSO("v2_mtp_residual_add_bf16")
        self.layerNormBF16PSO = try makePSO("v2_aux_layernorm_bf16")
        self.packQ8IndexerRowsPSO = try makePSO("v2_aux_pack_q8_indexer_rows")
        self.scoreQ8IndexerPagesPSO = try makePSO("v2_aux_score_q8_indexer_pages")
        self.mtpPackKVAndIdxRowsPSO = try makePSO("v2_mtp_pack_kv_and_indexer_rows")
        self.mtpSlidingSparseMQAPSO = try makePSO("v2_mtp_sliding_sparse_mqa_q8")
        self.shortlistActiveScorePSO = try makePSO("v2_mtp_score_active_vocab_q8")
        self.compactSelectedTreeKVRowsPSO = try makePSO("v2_aux_compact_selected_tree_kv_rows")
    }
}

/// Per-session `Tree-MTP v3` Eagle draft + active-vocabulary state (`0..<16`).
public struct V2SessionTreeMTPState: Sendable {
    /// Pending committed Eagle `(token, postFinalNormHiddenBF16[3072])` pairs produced by the
    /// preceding prefill or target verification step, ready for batched Hop-1 Eagle catch-up.
    public var pendingEagleTokens: [Int] = []
    public var pendingEagleHiddensBF16: [[UInt16]] = []
    /// Exact causal MTP token position cursor (`0 ..< 1,048,576`) matching `V2SlidingSinkMTPKV`.
    public var mtpCommittedPosition: Int = 0
    /// Bounded session-active vocabulary token IDs (`<= 512` unique recent prompt/output tokens)
    /// scored alongside the static `12,288` / `4,096` Tekken shortlist rows.
    public var activeVocabulary: [Int] = []
    public var activeVocabularySet: Set<Int> = []
    /// Synchronized rank-identical `SplitMix64` PRNG for stochastic `V2TreeRejectionSampler`.
    public var sampler: V2TreeRejectionSampler

    public init(seed: UInt64 = 0x5454_4444_5632_0000) {
        self.sampler = V2TreeRejectionSampler(seed: seed)
    }

    public mutating func reset(seed: UInt64) {
        pendingEagleTokens.removeAll(keepingCapacity: true)
        pendingEagleHiddensBF16.removeAll(keepingCapacity: true)
        mtpCommittedPosition = 0
        activeVocabulary.removeAll(keepingCapacity: true)
        activeVocabularySet.removeAll(keepingCapacity: true)
        sampler = V2TreeRejectionSampler(seed: seed)
    }

    public mutating func recordActiveTokens(_ tokens: [Int]) {
        for tok in tokens where (0..<V2TekkenDraftHead.vocabularySize).contains(tok) {
            if activeVocabularySet.contains(tok) { continue }
            if activeVocabulary.count >= V2TekkenDraftHead.activeVocabularyRowsPerSession {
                let evicted = activeVocabulary.removeFirst()
                activeVocabularySet.remove(evicted)
            }
            activeVocabulary.append(tok)
            activeVocabularySet.insert(tok)
        }
    }
}

/// Output of one multi-session `Tree-MTP v3` speculative draft + target tree verification step (`V2-M4.4`).
public struct V2TreeMTPStepOutput: Equatable, Sendable {
    public let sessionResults: [V2TreeVerifyResult]
    public let treeTemplate: V2TreeTemplate
    public let waveMode: V2AdaptiveWaveMode
    public let totalEmittedTokens: Int
    public let meanAcceptedTokens: Double

    public init(
        sessionResults: [V2TreeVerifyResult],
        treeTemplate: V2TreeTemplate,
        waveMode: V2AdaptiveWaveMode
    ) {
        self.sessionResults = sessionResults
        self.treeTemplate = treeTemplate
        self.waveMode = waveMode
        let total = sessionResults.reduce(0) { $0 + $1.acceptedCount }
        self.totalEmittedTokens = total
        self.meanAcceptedTokens = sessionResults.isEmpty
            ? 0.0
            : Double(total) / Double(sessionResults.count)
    }
}

/// Zero-allocation `Profile 0` (`100%` lossless `MXFP4`) cold-expert streamer (`V2-M3.3` / `V2-M4.4`).
///
/// Streams raw `835,584 B` (`816 KiB`) `MXFP4` slices from `models/mistral5nano-fast/node<rank+1>/experts.bin`
/// directly into the `201.25 MiB` `Dynamic Tier-1` region of `expertArenaBuffer` (`246` `816 KiB` slots fit inside
/// `370 * 544 KiB = 206,110,720 B` with **`0` extra `MTLBuffer` bytes**!), so `Profile 0` evaluates all `28 * 512`
/// experts in `100%` lossless `MXFP4` (`formatMXFP4_816K`) without repacking `models/mistral5nano-v2`.
internal final class V2Profile0MXFP4Streamer: @unchecked Sendable {
    private let fd: Int32
    private let sliceOffsetsByBlockAndExpert: [[UInt64]] // [28][512]
    private let pinnedMXFP4Offsets: [[Int]]              // [28][512] (-1 if pinned as HOBBIT or cold)
    private let maxMXFP4DynamicSlots: Int
    private let dynamicBasePtr: UnsafeMutableRawPointer
    private let dynamicBaseArenaOffset: Int
    private var slotKeys: [Int32]
    private var slotEpochs: [UInt64]
    private var keyToSlot: [Int16]
    private var clockHand: Int = 0
    private let lock = NSLock()

    init?(
        sourcePackagesRoot: URL,
        rank: Int,
        artifacts: V2LoadedNodeArtifacts
    ) throws {
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: sourcePackagesRoot,
            rank: rank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let nodeDirectory = reader.rootURL.appendingPathComponent(reader.nodeName, isDirectory: true)
        guard let firstExpertFile = reader.node.expertBlocks.first?.file else {
            return nil
        }
        let expertsURL = nodeDirectory.appendingPathComponent(firstExpertFile)
        guard FileManager.default.fileExists(atPath: expertsURL.path) else {
            return nil
        }
        let rawFD = open(expertsURL.path, O_RDONLY)
        guard rawFD >= 0 else { return nil }
        _ = fcntl(rawFD, F_NOCACHE, 1)

        var blockMap: [Int: Mistral5NanoExpertBlock] = [:]
        for desc in reader.node.expertBlocks {
            blockMap[desc.block] = desc
        }
        var offsets = Array(
            repeating: [UInt64](repeating: 0, count: V2Constants.routedExpertsPerBlock),
            count: V2Constants.moeBlockCount
        )
        for (ord, blkIdx) in artifacts.trunkLayout.moeBlockIndices.enumerated() {
            guard let desc = blockMap[blkIdx],
                  desc.recordCount == V2Constants.routedExpertsPerBlock,
                  Int(desc.recordBytes) == V2Constants.mxfp4SliceBytes
            else {
                close(rawFD)
                return nil
            }
            for e in 0..<V2Constants.routedExpertsPerBlock {
                offsets[ord][e] = desc.offset + UInt64(e) * desc.recordBytes
            }
        }

        var pinnedMX = Array(
            repeating: [Int](repeating: -1, count: V2Constants.routedExpertsPerBlock),
            count: V2Constants.moeBlockCount
        )
        if !V2MemoryArena.v3AllHobbit {
            // In the all-HOBBIT arena profile the manifest MXFP4 offsets are not
            // populated with MXFP4 bytes (the arena holds HOBBIT slices there).
            // Profile 0 must stream every lossless MXFP4 expert through its dynamic
            // MXFP4 slots instead of reading HOBBIT bytes as MXFP4.
            for entry in artifacts.manifest.hotExpertSlots where entry.isMXFP4 {
                pinnedMX[entry.moeOrdinal][Int(entry.expertID)] = Int(entry.arenaOffset)
            }
        }

        // In all-HOBBIT/exact arena modes Profile-0 may safely reuse the entire adaptive
        // Tier-1 region (everything before the MTP slots) as its temporary MXFP4 cache;
        // the cache metadata is invalidated after the reference pass. This lifts Profile-0
        // from 246 dynamic slots to the full T1 capacity and speeds up the 2,048-token gate.
        let p0Tier1Slots = V2MemoryArena.v3AllHobbit
            ? artifacts.arena.adaptiveTier1HobbitSlots
            : artifacts.arena.dynamicTier1HobbitSlots
        let dynRegionBytes = p0Tier1Slots * V2Constants.hobbitSliceBytes
        let mxSlots = dynRegionBytes / V2Constants.mxfp4SliceBytes // 2,529 in exact all-HOBBIT mode
        guard mxSlots >= 32 else {
            close(rawFD)
            return nil
        }
        // Variant G/E adaptive Tier-1 starts at the arena header and grows with the larger slice;
        // place Profile-0's temporary MXFP4 scratch at the start of that pool (never over the MTP
        // D-slice region), and invalidate the cache after the reference pass.
        let profile0DynamicBase = (V3VariantRuntime.isVariant || V3ExactMXFP4Runtime.enabled)
            ? V2MemoryArena.adaptiveTier1Offset
            : V2MemoryArena.dynamicTier1Offset

        self.fd = rawFD
        self.sliceOffsetsByBlockAndExpert = offsets
        self.pinnedMXFP4Offsets = pinnedMX
        self.maxMXFP4DynamicSlots = mxSlots
        self.dynamicBaseArenaOffset = profile0DynamicBase
        self.dynamicBasePtr = artifacts.arena.expertArenaBuffer.contents()
            .advanced(by: profile0DynamicBase)
        self.slotKeys = [Int32](repeating: -1, count: mxSlots)
        self.slotEpochs = [UInt64](repeating: 0, count: mxSlots)
        self.keyToSlot = [Int16](repeating: -1, count: V2Constants.totalTargetExperts)
    }

    deinit {
        if fd >= 0 {
            close(fd)
        }
    }

    func resetDynamicMappings() {
        lock.lock()
        for i in 0..<slotKeys.count {
            slotKeys[i] = -1
            slotEpochs[i] = 0
        }
        for i in 0..<keyToSlot.count {
            keyToSlot[i] = -1
        }
        clockHand = 0
        lock.unlock()
    }

    /// Resolves `100%` lossless `MXFP4` (`formatMXFP4_816K`) descriptors for all active experts in `moeOrdinal`.
    func resolveLosslessMXFP4Slots(
        moeOrdinal: Int,
        top10IDs: UnsafePointer<UInt16>,
        isPrimarySpine: UnsafePointer<UInt8>,
        rowCount: Int,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> [BimodalLatentMoEShaders.ExpertSlotDescriptor] {
        var neededSpine: [Int: Bool] = [:]
        for r in 0..<rowCount {
            let spine = isPrimarySpine[r] != 0
            for k in 0..<10 {
                let eid = Int(top10IDs[r * 10 + k])
                guard (0..<512).contains(eid) else { continue }
                neededSpine[eid] = (neededSpine[eid] ?? false) || spine
            }
        }

        lock.lock()
        defer { lock.unlock() }

        var descriptors = [BimodalLatentMoEShaders.ExpertSlotDescriptor](
            repeating: BimodalLatentMoEShaders.ExpertSlotDescriptor(
                arenaByteOffset: 0,
                format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatSkipOffSpineCold
            ),
            count: 512
        )

        let minProtected = activeGPUEpoch > 0 ? min(epoch, activeGPUEpoch) : epoch
        var pendingReads: [(expertID: Int, slot: Int, fileOffset: UInt64)] = []

        for eid in neededSpine.keys.sorted() {
            let pOff = pinnedMXFP4Offsets[moeOrdinal][eid]
            if pOff >= 0 {
                descriptors[eid] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: UInt64(pOff),
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                )
                continue
            }
            let key = moeOrdinal * 512 + eid
            let existing = Int(keyToSlot[key])
            if existing >= 0 && slotKeys[existing] == Int32(key) {
                if epoch > slotEpochs[existing] { slotEpochs[existing] = epoch }
                let off = dynamicBaseArenaOffset + existing * V2Constants.mxfp4SliceBytes
                descriptors[eid] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: UInt64(off),
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                )
                continue
            }

            // Allocate a dynamic 816 KiB MXFP4 slot inside Dynamic Tier-1
            var chosen: Int? = nil
            for _ in 0..<(maxMXFP4DynamicSlots * 2) {
                let cand = clockHand
                clockHand = (clockHand + 1) % maxMXFP4DynamicSlots
                let oldKey = Int(slotKeys[cand])
                if oldKey < 0 || slotEpochs[cand] < minProtected {
                    if oldKey >= 0 { keyToSlot[oldKey] = -1 }
                    chosen = cand
                    break
                }
            }
            guard let slot = chosen else {
                // If all 246 dynamic slots are pinned in this step, skip only if off-spine
                if neededSpine[eid] == true {
                    throw V2DistributedModelRunner.RunnerError.lookaheadFailed(
                        "Profile 0 exhausted 246 Dynamic Tier-1 MXFP4 slots at moeOrdinal=\(moeOrdinal)"
                    )
                }
                continue
            }
            slotKeys[slot] = Int32(key)
            slotEpochs[slot] = epoch
            keyToSlot[key] = Int16(slot)
            pendingReads.append((eid, slot, sliceOffsetsByBlockAndExpert[moeOrdinal][eid]))
            let off = dynamicBaseArenaOffset + slot * V2Constants.mxfp4SliceBytes
            descriptors[eid] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                arenaByteOffset: UInt64(off),
                format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
            )
        }

        // LBA-sort raw MXFP4 reads for sequential SSD throughput
        pendingReads.sort { $0.fileOffset < $1.fileOffset }
        for item in pendingReads {
            let dst = dynamicBasePtr.advanced(by: item.slot * V2Constants.mxfp4SliceBytes)
            var done = 0
            while done < V2Constants.mxfp4SliceBytes {
                let n = pread(
                    fd,
                    dst.advanced(by: done),
                    V2Constants.mxfp4SliceBytes - done,
                    off_t(item.fileOffset) + off_t(done)
                )
                guard n > 0 else {
                    throw V2DistributedModelRunner.RunnerError.lookaheadFailed(
                        "Profile 0 short pread on experts.bin at \(item.fileOffset) errno=\(errno)"
                    )
                }
                done += n
            }
        }
        return descriptors
    }
}
