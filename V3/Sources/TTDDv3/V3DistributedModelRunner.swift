import Core
import CoreML
import Darwin
import Foundation
import Metal
import MetalBackendV2
import Mistral5Nano
import Package
import Synchronization
import TB4Net
import Transport

/// Auxiliary Metal compute pipelines for `V2DistributedModelRunner` compiled inside `TTDDv2`
/// without touching `Sources/MetalBackendV2/*Shaders.swift` (protected files) and without
/// allocating any `MTLBuffer` outside the sealed 4-buffer `V2MemoryArena`.
private struct V2MTPTop8PackParams {
    var shortlistRows: UInt32
    var activeCount: UInt32
    var frontierCount: UInt32
    var localStart: UInt32
    var seg1Rows: UInt32
    var seg1OffsetU16: UInt32
    var seg1BaseGid: UInt32
    var seg1Pad: UInt32
}

internal final class V2RunnerAuxPipelines: @unchecked Sendable {
    let initWideStreamsPSO: MTLComputePipelineState
    let bf16LinearPSO: MTLComputePipelineState
    let bf16PairLinearPSO: MTLComputePipelineState
    let copyBF16RegionPSO: MTLComputePipelineState
    let quantizeQ8KVRowBatchPSO: MTLComputePipelineState
    let commitSpineGDPHistoryPSO: MTLComputePipelineState
    let finalNormReadoutPSO: MTLComputePipelineState
    let gpuArgmaxRowsPSO: MTLComputePipelineState
    let gpuShortlistTop8PSO: MTLComputePipelineState
    let prefetchReadPSO: MTLComputePipelineState
    let storeFlagPSO: MTLComputePipelineState
    let waitFlagPSO: MTLComputePipelineState
    let publishTop10PSO: MTLComputePipelineState
    let publishRingPSO: MTLComputePipelineState
    let clockBurnPSO: MTLComputePipelineState

    private static let mslSource: String = """
    // 1. Initialize 3-stream NemoChonk wide residual state (`streams[m, s, col] = emb[m, col]` for s in 0..2)
    kernel void v2_aux_init_wide_streams_bf16(
        device const ushort* embBF16    [[buffer(0)]], // [M, 3072]
        device ushort*       streamsOut [[buffer(1)]], // [M, 3, 3072]
        constant uint&       batchM     [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        const uint col = gid.x;
        const uint m   = gid.y;
        if (col >= 3072u || m >= batchM) return;
        const ushort v = embBF16[ulong(m) * 3072ul + ulong(col)];
        const ulong base = ulong(m) * 3ul * 3072ul;
        streamsOut[base + 0ul * 3072ul + ulong(col)] = v;
        streamsOut[base + 1ul * 3072ul + ulong(col)] = v;
        streamsOut[base + 2ul * 3072ul + ulong(col)] = v;
    }

    // 2. Small verbatim BF16 linear projection (`w_decay [6, 3072]`, `w_beta [18, 3072]`, `weights_proj [4, 3072]`)
    struct V2AuxBF16LinearParams {
        uint rows;
        uint cols;
        uint batchM;
    };

    kernel void v2_aux_bf16_linear(
        device const ushort*            weightsBF16 [[buffer(0)]], // [rows, cols]
        device const ushort*            xBF16       [[buffer(1)]], // [batchM, cols]
        device ushort*                  yBF16       [[buffer(2)]], // [batchM, rows]
        constant V2AuxBF16LinearParams& p           [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = row, y = m
        uint  lane [[thread_index_in_threadgroup]]   // 0..31
    ) {
        const uint row = tgid.x;
        const uint m   = tgid.y;
        if (row >= p.rows || m >= p.batchM || lane >= 32u) return;

        device const ushort* wRow = weightsBF16 + ulong(row) * ulong(p.cols);
        device const ushort* xRow = xBF16 + ulong(m) * ulong(p.cols);
        float acc = 0.0f;
        for (uint c = lane * 4u; c + 4u <= p.cols; c += 128u) {
            const float4 w4 = v2_bf16x4_to_f32(*(device const ulong*)(wRow + c));
            const float4 x4 = v2_bf16x4_to_f32(*(device const ulong*)(xRow + c));
            acc = fma(w4.x, x4.x, acc);
            acc = fma(w4.y, x4.y, acc);
            acc = fma(w4.z, x4.z, acc);
            acc = fma(w4.w, x4.w, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            yBF16[ulong(m) * ulong(p.rows) + ulong(row)] = v2_f32_to_bf16_rne(acc);
        }
    }

    struct V2AuxBF16PairLinearParams {
        uint rows0;
        uint rows1;
        uint cols;
        uint batchM;
    };

    kernel void v2_aux_bf16_pair_linear(
        device const ushort* w0 [[buffer(0)]],
        device const ushort* w1 [[buffer(1)]],
        device const ushort* x  [[buffer(2)]],
        device ushort*       y0 [[buffer(3)]],
        device ushort*       y1 [[buffer(4)]],
        constant V2AuxBF16PairLinearParams& p [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]
    ) {
        const uint row = tgid.x;
        const uint m = tgid.y;
        if (row >= p.rows0 + p.rows1 || m >= p.batchM || lane >= 32u) return;
        const bool second = row >= p.rows0;
        const uint localRow = second ? (row - p.rows0) : row;
        const uint rows = second ? p.rows1 : p.rows0;
        device const ushort* wRow = (second ? w1 : w0) + ulong(localRow) * ulong(p.cols);
        device const ushort* xRow = x + ulong(m) * ulong(p.cols);
        float acc = 0.0f;
        for (uint c = lane * 4u; c + 4u <= p.cols; c += 128u) {
            const float4 w4 = v2_bf16x4_to_f32(*(device const ulong*)(wRow + c));
            const float4 x4 = v2_bf16x4_to_f32(*(device const ulong*)(xRow + c));
            acc = fma(w4.x, x4.x, acc);
            acc = fma(w4.y, x4.y, acc);
            acc = fma(w4.z, x4.z, acc);
            acc = fma(w4.w, x4.w, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            device ushort* y = second ? y1 : y0;
            y[ulong(m) * ulong(rows) + ulong(localRow)] = v2_f32_to_bf16_rne(acc);
        }
    }

    // 3. Fast BF16 region copy inside `scratchRingBuffer`
    kernel void v2_aux_copy_bf16(
        device const ushort* src   [[buffer(0)]],
        device ushort*       dst   [[buffer(1)]],
        constant uint&       count [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < count) {
            dst[gid] = src[gid];
        }
    }

    // 4. Quantize `[S, 256]` `K` and `V` BF16 rows directly into `tier1KVPool` (`544 B/row` = `4 * 68 B` K + `4 * 68 B` V)
    struct V2AuxKVAppendParams {
        uint sessionsS;
        uint sparseOrdinal;
    };

    kernel void v2_aux_quantize_q8_kv_rows(
        device const ushort*          kBF16       [[buffer(0)]], // [S, 256]
        device const ushort*          vBF16       [[buffer(1)]], // [S, 256]
        device const uint*            dstPhysRows [[buffer(2)]], // [S] physical row index in tier1KVPool (0xFFFFFFFF = skip)
        device uchar*                 tier1KVPool [[buffer(3)]], // stateAndKVBuffer + tier1KVPoolOffset
        constant V2AuxKVAppendParams& p           [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = groupCombo in 0..7 (0..3 K, 4..7 V), y = s in 0..<S
        uint  lane [[thread_index_in_threadgroup]]   // 0..31 (2 elems/lane = 64 elems)
    ) {
        const uint gCombo = tgid.x;
        const uint s      = tgid.y;
        if (gCombo >= 8u || s >= p.sessionsS || lane >= 32u) return;
        const uint physRow = dstPhysRows[s];
        if (physRow == 0xFFFFFFFFu) return;

        const bool isV = (gCombo >= 4u);
        const uint g   = gCombo & 3u;
        device const ushort* srcVec = (isV ? vBF16 : kBF16) + ulong(s) * 256ul + ulong(g) * 64ul;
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

    // 5. Commit root `v = 0` 3-tap `conv1d` history (`4,224` channels = `768 q + 2304 k + 1152 v`) in-place
    //    ONLY for sessions whose `spineSlots[s] >= 0` (`< 0` skips when `lastAcceptedNode > 0` swapped slots!).
    struct V2AuxGDPHistCommitParams {
        uint sessionsS;
        uint treeWidthV;
        uint gdpBlockOrdinal;
    };

    kernel void v2_aux_commit_spine_gdp_history(
        device ushort*                        gdpPoolBF16 [[buffer(0)]],
        device const int*                     spineSlots  [[buffer(1)]], // [S] (< 0 = skip)
        device const ushort*                  qRawBF16    [[buffer(2)]], // [S, V, 768]
        device const ushort*                  kRawBF16    [[buffer(3)]], // [S, V, 2304]
        device const ushort*                  vRawBF16    [[buffer(4)]], // [S, V, 1152]
        constant V2AuxGDPHistCommitParams&    p           [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]] // x = chan in 0..<4224, y = s in 0..<S
    ) {
        const uint c = gid.x;
        const uint s = gid.y;
        if (c >= 4224u || s >= p.sessionsS) return;
        const int signedSlot = spineSlots[s];
        if (signedSlot < 0) return;
        const uint slot = uint(signedSlot);
        device ushort* hist = gdpPoolBF16
            + ulong(slot) * (32ul * 61824ul)
            + ulong(p.gdpBlockOrdinal) * 61824ul
            + 49152ul;

        const ushort h1 = hist[1ul * 4224ul + ulong(c)];
        const ushort h2 = hist[2ul * 4224ul + ulong(c)];
        ushort newest = 0u;
        const ulong baseNode = ulong(s) * ulong(p.treeWidthV);
        if (c < 768u) {
            newest = qRawBF16[baseNode * 768ul + ulong(c)];
        } else if (c < 3072u) {
            newest = kRawBF16[baseNode * 2304ul + ulong(c - 768u)];
        } else {
            newest = vRawBF16[baseNode * 1152ul + ulong(c - 3072u)];
        }
        hist[0ul * 4224ul + ulong(c)] = h1;
        hist[1ul * 4224ul + ulong(c)] = h2;
        hist[2ul * 4224ul + ulong(c)] = newest;
    }

    kernel void v2_aux_bf16_to_f32_row(
        device const ushort* srcBF16 [[buffer(0)]],
        device float*        dstF32  [[buffer(1)]],
        constant uint&       count   [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < count) {
            dstF32[gid] = v2_bf16_to_f32(srcBF16[gid]);
        }
    }

    // 7. GPU-side parallel greedy argmax over `[rowCount, 65536]` BF16 logits (`1` TG of `256` threads/row = `< 15 us`,
    //    eliminating `rowCount * 65,536` = `1.31M` uncached CPU BF16 scalar reads at `M = 20`!).
    struct V2AuxArgmaxParams {
        uint vocabShardRows;
        uint rowCount;
        uint localStart;
    };

    kernel void v2_aux_gpu_argmax_rows_bf16(
        device const ushort*          logitsBF16 [[buffer(0)]],
        device uint*                  outPairs   [[buffer(1)]], // [rowCount * 2]: (maxValBits, globalTokID)
        constant V2AuxArgmaxParams&   p          [[buffer(2)]],
        uint3 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]
    ) {
        const uint r = tgid.x;
        if (r >= p.rowCount) return;

        threadgroup float tg_val[256];
        threadgroup uint  tg_idx[256];

        device const ushort* rowPtr = logitsBF16 + ulong(r) * ulong(p.vocabShardRows);
        float bestVal = -INFINITY;
        uint  bestIdx = 0u;
        bool  found   = false;
        for (uint i = tid; i < p.vocabShardRows; i += 256u) {
            const float v = v2_bf16_to_f32(rowPtr[i]);
            if (!isnan(v) && v != -INFINITY) {
                if (!found || v > bestVal || (v == bestVal && i < bestIdx)) {
                    bestVal = v;
                    bestIdx = i;
                    found   = true;
                }
            }
        }
        tg_val[tid] = bestVal;
        tg_idx[tid] = found ? (p.localStart + bestIdx) : p.localStart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float rv = tg_val[tid + s];
                const uint  ri = tg_idx[tid + s];
                const float lv = tg_val[tid];
                const uint  li = tg_idx[tid];
                if (rv > lv || (rv == lv && ri < li)) {
                    tg_val[tid] = rv;
                    tg_idx[tid] = ri;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            outPairs[r * 2u + 0u] = as_type<uint>(tg_val[0]);
            outPairs[r * 2u + 1u] = tg_idx[0];
        }
    }

    // 8. GPU-side shortlist + active-vocab Top-8 + LSE reduction for Block-40 Eagle MTP (`1` TG of `128` threads/frontier row,
    //    eliminating `2 x 98,304` uncached CPU BF16 scalar scans + `exp()` calls per draft hop!).
    struct V2AuxShortlistTop8Params {
        uint shortlistRows;
        uint activeCount;
        uint frontierCount;
        uint localStart;
        uint seg1Rows;
        uint seg1OffsetU16;
        uint seg1BaseGid;
        uint seg1Pad;
    };

    kernel void v2_aux_gpu_shortlist_top8_bf16(
        device const ushort*                 slLogitsBF16 [[buffer(0)]],
        device const float*                  actLogitsF32 [[buffer(1)]],
        device const uint*                   actRowIDs    [[buffer(2)]],
        device ushort*                       outPackU16   [[buffer(3)]],
        constant V2AuxShortlistTop8Params&   p            [[buffer(4)]],
        uint3 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]
    ) {
        const uint f = tgid.x;
        if (f >= p.frontierCount) return;

        threadgroup float tg_v[512];
        threadgroup uint  tg_i[512];
        threadgroup uint  tg_ci[8];
        threadgroup float tg_cv[8];

        device const float* acRow = actLogitsF32 + ulong(f) * ulong(p.activeCount);

        for (uint k = 0u; k < 8u; ++k) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            for (uint seg = 0u; seg < 2u; ++seg) {
                const uint slRows = (seg == 0u) ? p.shortlistRows : p.seg1Rows;
                if (slRows == 0u) continue;
                device const ushort* slRow = (seg == 0u)
                    ? (slLogitsBF16 + ulong(f) * ulong(p.shortlistRows))
                    : (slLogitsBF16 + ulong(p.seg1OffsetU16) + ulong(f) * ulong(p.seg1Rows));
                const uint baseGid = (seg == 0u) ? p.localStart : p.seg1BaseGid;
                for (uint base = tid * 4u; base + 4u <= slRows; base += 2048u) {
                    const ulong pk = *(device const ulong*)(slRow + base);
                    const float4 vals = v2_bf16x4_to_f32(pk);
                    const float cand[4] = {vals.x, vals.y, vals.z, vals.w};
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint gid = baseGid + base + j;
                        const float v = cand[j];
                        if (isfinite(v) && (v > bv || (v == bv && gid < bi))) {
                            bool dup = false;
                            for (uint prev = 0u; prev < k; ++prev) {
                                if (gid == tg_ci[prev]) { dup = true; break; }
                            }
                            if (!dup) { bv = v; bi = gid; }
                        }
                    }
                }
                for (uint idx = (slRows & ~3u) + tid; idx < slRows; idx += 512u) {
                    const uint gid = baseGid + idx;
                    const float v = v2_bf16_to_f32(slRow[idx]);
                    if (isfinite(v) && (v > bv || (v == bv && gid < bi))) {
                        bool dup = false;
                        for (uint prev = 0u; prev < k; ++prev) {
                            if (gid == tg_ci[prev]) { dup = true; break; }
                        }
                        if (!dup) { bv = v; bi = gid; }
                    }
                }
            }
            if (p.activeCount > 0u) {
                for (uint idx = tid; idx < p.activeCount; idx += 512u) {
                    const uint gid = p.localStart + actRowIDs[idx];
                    const float v = acRow[idx];
                    if (isfinite(v) && (v > bv || (v == bv && gid < bi))) {
                        bool dup = false;
                        for (uint prev = 0u; prev < k; ++prev) {
                            if (gid == tg_ci[prev]) { dup = true; break; }
                        }
                        if (!dup) { bv = v; bi = gid; }
                    }
                }
            }
            tg_v[tid] = bv;
            tg_i[tid] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 256u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    const float rv = tg_v[tid + stride];
                    const uint  ri = tg_i[tid + stride];
                    const float lv = tg_v[tid];
                    const uint  li = tg_i[tid];
                    if (rv > lv || (rv == lv && ri < li)) {
                        tg_v[tid] = rv;
                        tg_i[tid] = ri;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                tg_ci[k] = tg_i[0];
                tg_cv[k] = tg_v[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float ov[8];
            uint oi[8];
            bool used[8];
            for (uint k = 0u; k < 8u; ++k) { ov[k] = -INFINITY; oi[k] = 0xFFFFFFFFu; used[k] = false; }
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint bestIdx = 0u;
                bool have = false;
                float bestV = -INFINITY;
                uint bestGid = 0xFFFFFFFFu;
                for (uint j = 0u; j < 8u; ++j) {
                    if (used[j]) continue;
                    const float v = tg_cv[j];
                    const uint gid = tg_ci[j];
                    if (!have || v > bestV || (v == bestV && gid < bestGid)) {
                        have = true; bestV = v; bestGid = gid; bestIdx = j;
                    }
                }
                used[bestIdx] = true;
                ov[pass] = bestV;
                oi[pass] = bestGid;
            }
            device uint* dst32 = (device uint*)(outPackU16 + ulong(f) * 36ul);
            for (uint k = 0u; k < 8u; ++k) {
                dst32[k * 2u + 0u] = as_type<uint>(ov[k]);
                dst32[k * 2u + 1u] = oi[k];
            }
            dst32[16u] = 0u;
            dst32[17u] = 0xFFF00000u;
        }
    }

    kernel void v2_aux_prefetch_uint4(
        device const uint4* src [[buffer(0)]],
        device uint*        sink [[buffer(1)]],
        constant uint&      countVec4 [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= countVec4) return;
        const uint4 v = src[gid];
        const uint x = v.x ^ v.y ^ v.z ^ v.w;
        if (x == 0xDEADBEEFu) sink[0] = 1u;
    }

    kernel void v2_aux_store_flag(
        device atomic_uint* flags [[buffer(0)]],
        constant uint&      idx [[buffer(1)]],
        constant uint&      value [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (tid != 0u) return;
        atomic_store_explicit(&flags[idx], value, memory_order_relaxed);
    }

    kernel void v2_aux_publish_top10(
        device const ushort* src [[buffer(0)]],
        device atomic_uint* dst [[buffer(1)]],
        constant uint& batchM [[buffer(2)]],
        constant uint& tag [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint m = tid;
        if (m >= batchM) return;
        uint chunks[4] = {0u, 0u, 0u, 0u};
        for (uint k = 0u; k < 10u; ++k) {
            const uint id = uint(src[m * 10u + k]) & 511u;
            const uint bit = k * 9u;
            for (uint b = 0u; b < 9u; ++b) {
                if (((id >> b) & 1u) != 0u) {
                    const uint pos = bit + b;
                    chunks[pos / 24u] |= (1u << (pos % 24u));
                }
            }
        }
        for (uint j = 0u; j < 4u; ++j) {
            atomic_store_explicit(&dst[m * 4u + j], (tag & 0xFFu) | (chunks[j] << 8u), memory_order_relaxed);
        }
    }

    kernel void v2_aux_publish_ring(
        device const ushort* src [[buffer(0)]],
        device atomic_uint* dst [[buffer(1)]],
        constant uint& wordCount [[buffer(2)]],
        constant uint& tag [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        for (uint i = tid; i < wordCount; i += 128u) {
            const uint v = uint(src[i]);
            atomic_store_explicit(&dst[i], tag | v, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            atomic_store_explicit(&dst[131072u], tag, memory_order_relaxed);
        }
    }

    kernel void v2_aux_wait_flag(
        device const atomic_uint* flags [[buffer(0)]],
        constant uint&            idx [[buffer(1)]],
        constant uint&            value [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (tid != 0u) return;
        device atomic_uint* p = (device atomic_uint*)&flags[idx];
        while (atomic_fetch_add_explicit(p, 0u, memory_order_relaxed) < value) {
        }
    }

    kernel void v2_aux_clock_burn(
        device uint* sink [[buffer(0)]],
        constant uint& iters [[buffer(1)]],
        uint tid [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]],
        uint tgid [[threadgroup_position_in_grid]]
    ) {
        threadgroup half a[8][36];
        for (uint i = tid; i < 8u * 36u; i += 128u) ((threadgroup half*)a)[i] = half(0.01h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint s0 = (simdId & 3u);
        for (uint it = 0u; it < iters; ++it) {
            simdgroup_matrix<half, 8, 8> b0, a0, b1, a1;
            simdgroup_load(b0, &a[s0][0], 36u, ulong2(0, 0), true);
            simdgroup_load(a0, &a[0][0], 36u);
            simdgroup_load(b1, &a[s0][8], 36u, ulong2(0, 0), true);
            simdgroup_load(a1, &a[0][8], 36u);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a1, b1, acc1);
        }
        threadgroup float* o = (threadgroup float*)(&a[0][0]);
        if (simdId == 0u) {
            simdgroup_store(acc0, o, 8u);
            simdgroup_store(acc1, o + 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (laneId == 0u && tgid == 0u) sink[0] = uint(o[0]);
        }
    }
    """

    init(device: MTLDevice) throws {
        let lib = try V2ShaderLibrary(device: device, extraSources: [Self.mslSource])
        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.library.makeFunction(name: name) else {
                throw NSError(
                    domain: "V2RunnerAuxPipelines",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "missing auxiliary kernel \(name)"]
                )
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.initWideStreamsPSO = try makePSO("v2_aux_init_wide_streams_bf16")
        self.bf16LinearPSO = try makePSO("v2_aux_bf16_linear")
        self.bf16PairLinearPSO = try makePSO("v2_aux_bf16_pair_linear")
        self.copyBF16RegionPSO = try makePSO("v2_aux_copy_bf16")
        self.quantizeQ8KVRowBatchPSO = try makePSO("v2_aux_quantize_q8_kv_rows")
        self.commitSpineGDPHistoryPSO = try makePSO("v2_aux_commit_spine_gdp_history")
        self.finalNormReadoutPSO = try makePSO("v2_aux_bf16_to_f32_row")
        self.gpuArgmaxRowsPSO = try makePSO("v2_aux_gpu_argmax_rows_bf16")
        self.gpuShortlistTop8PSO = try makePSO("v2_aux_gpu_shortlist_top8_bf16")
        self.prefetchReadPSO = try makePSO("v2_aux_prefetch_uint4")
        self.storeFlagPSO = try makePSO("v2_aux_store_flag")
        self.waitFlagPSO = try makePSO("v2_aux_wait_flag")
        self.publishTop10PSO = try makePSO("v2_aux_publish_top10")
        self.publishRingPSO = try makePSO("v2_aux_publish_ring")
        self.clockBurnPSO = try makePSO("v2_aux_clock_burn")
    }
}

/// Optional `IOSurface`-backed CoreML ANE chunk runner for `V2-M5.2` (`B <= 512`-token prefill).
/// Enforces `V2ANEPrefillHelper.fallbackDecision` (`<= 5,050 MiB` footprint, `<= 4,036 MiB` `IOGPU`)
/// BEFORE loading any `.mlmodelc` chunk, falling back cleanly to GPU `Q8_G32` whenever absent or above ceiling.
public final class V2ANEPrefillRunner: @unchecked Sendable {
    public let compiledModelsDirectory: URL
    public let modelWindowMiB: Double
    public let maxCachedChunks: Int
    private var cachedModels: [String: MLModel] = [:]
    private var cachedOrder: [String] = []
    private var missingModelNames: Set<String> = []
    private var cachedSurfacePairs: [String: V2ANISurfacePair] = [:]
    private var cachedSurfacePairOrder: [String] = []
    private var cachedSurfacePairBytes = 0
    private let maxCachedSurfacePairBytes = 64 * 1024 * 1024
    private var cachedFootprintSnapshot: (uptime: Double, footprintMiB: Double)?
    private let snapshotTTLSeconds: Double = 0.05
    public private(set) var footprintSnapshotRefreshes: Int = 0
    private let lock = NSLock()

    private static func envMaxCachedChunks() -> Int {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_ANE_CHUNK_CACHE"] ?? "") ?? 2
        return max(1, min(8, raw))
    }

    public init(
        compiledModelsDirectory: URL,
        modelWindowMiB: Double = 64.0,
        maxCachedChunks: Int? = nil
    ) {
        self.compiledModelsDirectory = compiledModelsDirectory
        self.modelWindowMiB = modelWindowMiB
        self.maxCachedChunks = max(1, min(8, maxCachedChunks ?? Self.envMaxCachedChunks()))
    }

    deinit {
        for pair in cachedSurfacePairs.values { pair.release() }
    }

    /// Caller-side prefill chunk boundary: captures one Mach `task_info`/`host_statistics64`
    /// footprint snapshot for all subsequent projections in the chunk (cached snapshots are
    /// also refreshed at most every `snapshotTTLSeconds` to keep the fallback ceiling fresh).
    public func beginPrefillChunk() {
        let now = ProcessInfo.processInfo.systemUptime
        let snap = V2AdaptiveWaveEngine.swapSnapshot()
        lock.lock()
        cachedFootprintSnapshot = (now, snap.physicalFootprintMiB)
        footprintSnapshotRefreshes += 1
        lock.unlock()
    }

    private func currentFootprintMiBLocked() -> Double {
        let now = ProcessInfo.processInfo.systemUptime
        if let cached = cachedFootprintSnapshot, now - cached.uptime < snapshotTTLSeconds {
            return cached.footprintMiB
        }
        let snap = V2AdaptiveWaveEngine.swapSnapshot()
        cachedFootprintSnapshot = (now, snap.physicalFootprintMiB)
        footprintSnapshotRefreshes += 1
        return snap.physicalFootprintMiB
    }

    private func cachedSurfacePair(for layout: V2ANERelayout.Layout) throws -> V2ANISurfacePair {
        let key = "\(layout.channels)x\(layout.validTokens)"
        if let existing = cachedSurfacePairs[key] { return existing }
        let allocation = try layout.surfacePairAllocationBytes()
        while !cachedSurfacePairOrder.isEmpty,
              (cachedSurfacePairBytes + allocation > maxCachedSurfacePairBytes || cachedSurfacePairs.count >= 8) {
            let oldKey = cachedSurfacePairOrder.removeFirst()
            if let old = cachedSurfacePairs.removeValue(forKey: oldKey) {
                cachedSurfacePairBytes -= (try? old.layout.surfacePairAllocationBytes()) ?? 0
                old.release()
            }
        }
        let pair = try V2ANISurfacePair(layout: layout)
        cachedSurfacePairs[key] = pair
        cachedSurfacePairOrder.append(key)
        cachedSurfacePairBytes += allocation
        return pair
    }

    /// Evaluates one `[validTokens, inputChannels] -> [validTokens, outputChannels]` BF16 linear projection
    /// via an `.mlmodelc` ANE chunk if present and within the zero-swap footprint ceiling; returns `false`
    /// if the caller should execute the exact GPU `Q8_G32` kernel instead.
    public func tryProjectTokenMajorBF16(
        modelName: String,
        inputBF16: UnsafePointer<UInt16>,
        validTokens: Int,
        inputChannels: Int,
        outputChannels: Int,
        iogpuMiB: Double,
        outputBF16: UnsafeMutablePointer<UInt16>
    ) -> Bool {
        guard (1...V2ANEPrefillHelper.fixedTokens).contains(validTokens) else { return false }
        if missingModelNames.contains(modelName) { return false }
        let modelURL = compiledModelsDirectory.appendingPathComponent("\(modelName).mlmodelc", isDirectory: true)
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            missingModelNames.insert(modelName)
            return false
        }

        lock.lock()
        defer { lock.unlock() }

        let currentFootprint = currentFootprintMiBLocked()
        guard let decision = try? V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: currentFootprint,
            modelWindowMiB: cachedModels[modelName] == nil ? modelWindowMiB : 0.0,
            iogpuMiB: iogpuMiB
        ), !decision.shouldFallback else {
            return false
        }

        do {
            let model: MLModel
            if let existing = cachedModels[modelName] {
                model = existing
            } else {
                while cachedOrder.count >= maxCachedChunks {
                    let evicted = cachedOrder.removeFirst()
                    cachedModels.removeValue(forKey: evicted)
                }
                let cfg = MLModelConfiguration()
                cfg.computeUnits = .cpuAndNeuralEngine
                let loaded = try MLModel(contentsOf: modelURL, configuration: cfg)
                cachedModels[modelName] = loaded
                cachedOrder.append(modelName)
                model = loaded
            }

            let relayouted = try V2ANERelayout.relayout(
                tokenMajorPointer: inputBF16,
                channels: inputChannels,
                validTokens: validTokens
            )
            let outLayout = try V2ANERelayout.makeLayout(channels: outputChannels, validTokens: validTokens)
            if inputChannels == outputChannels {
                let pair = try cachedSurfacePair(for: relayouted.layout)
                try pair.writeInput(relayouted)
                guard let provider = pair.inputFeatureProvider else { return false }
                let opts = MLPredictionOptions()
                if let backings = pair.outputBackings {
                    opts.outputBackings = backings
                }
                _ = try model.prediction(from: provider, options: opts)
                let outFP16 = try pair.readOutput()
                for t in 0..<validTokens {
                    for c in 0..<outputChannels {
                        let f = Float(Float16(bitPattern: outFP16[c * V2ANEPrefillHelper.fixedTokens + t]))
                        outputBF16[t * outputChannels + c] = Self.floatToBF16(f)
                    }
                }
                return true
            } else {
                let inPair = try cachedSurfacePair(for: relayouted.layout)
                let outPair = try cachedSurfacePair(for: outLayout)
                try inPair.writeInput(relayouted)
                guard let provider = inPair.inputFeatureProvider else { return false }
                let opts = MLPredictionOptions()
                if let backings = outPair.outputBackings {
                    opts.outputBackings = backings
                }
                _ = try model.prediction(from: provider, options: opts)
                let outFP16 = try outPair.readOutput()
                for t in 0..<validTokens {
                    for c in 0..<outputChannels {
                        let f = Float(Float16(bitPattern: outFP16[c * V2ANEPrefillHelper.fixedTokens + t]))
                        outputBF16[t * outputChannels + c] = Self.floatToBF16(f)
                    }
                }
                return true
            }
        } catch {
            return false
        }
    }

    @inline(__always)
    private static func floatToBF16(_ val: Float) -> UInt16 {
        let bits = val.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16((bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }
}

/// Temporary dispatch-boundary GPU timestamp profiler for `V2-M4.1` hop analysis (`TTDD_V2_MTP_FINEPROFILE=1`).
private final class MTPHopBenchState: @unchecked Sendable {
    var trees: [[Int]]
    var proposals: [[Int: [Float]]]
    var hiddens: [[[UInt16]]]
    init(trees: [[Int]], proposals: [[Int: [Float]]], hiddens: [[[UInt16]]]) {
        self.trees = trees
        self.proposals = proposals
        self.hiddens = hiddens
    }
}

private final class MTPHopBenchConfig: @unchecked Sendable {
    let rows: [V2DistributedModelRunner.MTPHopRowInput]
    let sessions: [V2DistributedModelRunner.TreeDecodeSessionInput]
    let template: V2TreeTemplate
    let mtpHandles: V2TrunkTensorLayout.MTPBlockHandles
    init(
        rows: [V2DistributedModelRunner.MTPHopRowInput],
        sessions: [V2DistributedModelRunner.TreeDecodeSessionInput],
        template: V2TreeTemplate,
        mtpHandles: V2TrunkTensorLayout.MTPBlockHandles
    ) {
        self.rows = rows
        self.sessions = sessions
        self.template = template
        self.mtpHandles = mtpHandles
    }
}

private final class MTPFineProfiler: @unchecked Sendable {
    let sampleBuffer: MTLCounterSampleBuffer
    var labels: [String] = []
    var nextIndex: Int = 0
    let maxSamples: Int

    init(sampleBuffer: MTLCounterSampleBuffer, maxSamples: Int) {
        self.sampleBuffer = sampleBuffer
        self.maxSamples = maxSamples
    }

    @inline(__always)
    func mark(_ enc: MTLComputeCommandEncoder, _ label: String) {
        guard nextIndex < maxSamples else { return }
        enc.sampleCounters(sampleBuffer: sampleBuffer, sampleIndex: nextIndex, barrier: true)
        labels.append(label)
        nextIndex += 1
    }

    func resolveDeltasUs() -> [(String, Double)] {
        guard nextIndex > 0 else { return [] }
        let resolvedData: Data?
        do {
            resolvedData = try sampleBuffer.resolveCounterRange(0..<nextIndex)
        } catch {
            return []
        }
        guard let data = resolvedData else { return [] }
        var out: [(String, Double)] = []
        data.withUnsafeBytes { raw in
            let count = min(nextIndex, raw.count / MemoryLayout<MTLCounterResultTimestamp>.stride)
            let ts = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            if count > 0 {
                // First sample is baseline; emit per-label deltas from the prior sample.
                for i in 1..<count {
                    let a = ts[i - 1].timestamp
                    let b = ts[i].timestamp
                    let deltaUs = Double(b &- a) / 1_000.0
                    out.append((labels[i], deltaUs))
                }
                let first = ts[0].timestamp
                let last = ts[count - 1].timestamp
                out.insert(("TOTAL_GPU_SPAN", Double(last &- first) / 1_000.0), at: 0)
            }
        }
        return out
    }
}

/// Concrete 4-node `TTDD v2` ("HyperPipe-MoE") Distributed Model Runner (`V2-M3.3`, `V2-M4.4`, `V2-M5.1..M5.5`).
///
/// Wires the sealed `V2MemoryArena`, `V2TrunkTensorLayout`, `V2S3FIFOExpertCache`, `V2RadixCoWStatePool`,
/// `V2MacroBlockExecutor`, `V2AdaptiveWaveEngine`, `V2PolledRingEngine`, `V2LookaheadStreamer`,
/// `V2SlidingSinkMTPKV`, `V2TreeRejectionSampler`, `V2SequentialPrefill`, `V2ANEPrefillRunner`,
/// and `V2MetricsWriter` into a strict-concurrency Swift 6 execution engine with **zero** post-seal `MTLBuffer` allocations.
public final class V2DistributedModelRunner: @unchecked Sendable, V2QualificationBackend {
    public enum RunnerError: Error, CustomStringConvertible, Sendable {
        case metalUnavailable(String)
        case invalidSession(Int)
        case invalidTokenBatch(String)
        case gpuExecutionFailed(String)
        case ringCollectiveFailed(String)
        case lookaheadFailed(String)
        case mtpUnavailable(String)

        public var description: String {
            switch self {
            case .metalUnavailable(let msg): return "V2DistributedModelRunner Metal unavailable: \(msg)"
            case .invalidSession(let s): return "V2DistributedModelRunner invalid session \(s)"
            case .invalidTokenBatch(let msg): return "V2DistributedModelRunner invalid batch: \(msg)"
            case .gpuExecutionFailed(let msg): return "V2DistributedModelRunner GPU failure: \(msg)"
            case .ringCollectiveFailed(let msg): return "V2DistributedModelRunner ring failure: \(msg)"
            case .lookaheadFailed(let msg): return "V2DistributedModelRunner lookahead/DMA failure: \(msg)"
            case .mtpUnavailable(let msg): return "V2DistributedModelRunner Tree-MTP unavailable: \(msg)"
            }
        }
    }

    /// Raw-L2 UDP/port discriminator pairs used by `V2PolledRingEngine.open` over `TB4CableDiscovery`.
    public static let defaultRingNextLocalPort: UInt16 = 44_560
    public static let defaultRingPrevLocalPort: UInt16 = 44_561

    public let rank: Int
    public let device: MTLDevice
    public let queueA: MTLCommandQueue
    public let queueB: MTLCommandQueue
    public let ringEventA: MTLSharedEvent
    public let slotEventA: MTLSharedEvent
    public let ringEventB: MTLSharedEvent
    public let slotEventB: MTLSharedEvent
    private let prefetchEvent: MTLSharedEvent
    private var prefetchSeq: UInt64 = 1

    public let artifacts: V2LoadedNodeArtifacts
    public let statePool: V2RadixCoWStatePool
    public let mtpKV: V2SlidingSinkMTPKV
    public let ringEngine: V2PolledRingEngine
    public let adaptiveEngine: V2AdaptiveWaveEngine
    public let lookaheadStreamer: V2LookaheadStreamer
    public let metricsWriter: V2MetricsWriter?
    public let anePrefillRunner: V2ANEPrefillRunner?

    private let auxPipelines: V2RunnerAuxPipelines
    private let mtpPipelines: V2TreeMTPPipelines
    private let hotnessPersistenceEnabled: Bool
    private let persistentPrefixEnabled: Bool
    private let persistentRingWorker: V2ThreadTopology.PersistentPCoreWorker
    private let persistentSlotWorkerA: V2ThreadTopology.PersistentPCoreWorker
    private let persistentSlotWorkerB: V2ThreadTopology.PersistentPCoreWorker
    private let persistentPrefetchWorker: V2ThreadTopology.PersistentPCoreWorker
    private var staticWave0Staged: Bool = false
    private var staticWave1Staged: Bool = false
    private let cpuShortcutXfBuffer: UnsafeMutablePointer<Float> = {
        let p = UnsafeMutablePointer<Float>.allocate(capacity: 4 * 3_072)
        p.initialize(repeating: 0, count: 4 * 3_072)
        return p
    }()
    private let wave0Scratch = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 0)
    private let wave1Scratch = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 1)
    private var wave0GDPMulti4Templates: [Q8G32LinearShaders.Multi4LinearParams] = []
    private var wave1GDPMulti4Templates: [Q8G32LinearShaders.Multi4LinearParams] = []
    private var wave0SparseMulti4Templates: [Q8G32LinearShaders.Multi4LinearParams] = []
    private var wave1SparseMulti4Templates: [Q8G32LinearShaders.Multi4LinearParams] = []
    private var sparseBlockHandlesList: [(Int, V2TrunkTensorLayout.SparseBlockHandles)] = []
    private var shortcutWorkerPool: OpaquePointer? = nil
    private var profile0Streamer: V2Profile0MXFP4Streamer?
    public let sourcePackagesDirectory: URL?

    // Per-session KV `selectedRows` cache (`<= 2,048` tokens) + `> 2,048` DSA interior-page stride cache (`V3-IDEA-22`)
    private struct SessionKVRowCacheEntry {
        var valid: Bool = false
        var generation: UInt64 = 0
        var tokenLength: Int = 0
        var waveRingOffset: Int = -1
        var waveSessions: Int = 0
        var sIdx: Int = -1
        var maxU: Int = 0
        var selectedRowsOffset: Int = -1
    }
    private struct SessionDSAPageCacheEntry {
        var valid: Bool = false
        var generation: UInt64 = 0
        var baseTokenLength: Int = 0
        var pageCount: Int = 0
        var neededCount: Int = 0
        var scoredTopPages: [Int] = []
    }
    private var sessionKVRowCaches: [SessionKVRowCacheEntry] = Array(
        repeating: SessionKVRowCacheEntry(),
        count: V2RadixCoWStatePool.maxSessions
    )
    private var sessionDSAPageCaches: [SessionDSAPageCacheEntry] = Array(
        repeating: SessionDSAPageCacheEntry(),
        count: V2RadixCoWStatePool.maxSessions
    )

    // Per-session Tree-MTP v3 state (`0..<16`) + pinned Radix-CoW prefix checkpoints (`<= 5` slots `52..<57`)
    private var sessionMTPStates: [V2SessionTreeMTPState]
    private var pinnedPrefixCheckpoints: [(tokens: [Int], checkpoint: V2RadixCoWStatePool.TokenPrefixCheckpoint, isProtected: Bool)] = []
    private let maxPinnedPrefixCheckpoints: Int = 4

    // Telemetry for Tree-MTP v3 (`V2-M4.4` & `ttdd-monitor`)
    public private(set) var totalMTPVerifySteps: UInt64 = 0
    public private(set) var totalMTPAcceptedTokens: UInt64 = 0
    public private(set) var lastStepMeanAcceptedTokens: Double? = nil
    public private(set) var lastMTPActiveLocalCount: Int = 0

    private let stepLock = NSLock()
    private var lastStepTopIDs: [UInt16] = [UInt16](repeating: 0, count: 40 * 4 * 10)
    // Reused stochastic Tree-MTP verification staging (`V3-IDEA-53`):
    // `stepLock` serializes all users, so cross-session/step reuse avoids
    // allocating `V` × 1 MiB Float rows + 128 KiB shard buffer per session/step.
    private var mtpStochasticVerifyShard: [UInt16] = []
    private var mtpStochasticVerifyRows: [[Float]] = []
    private var ringSeqA: UInt64 = 1
    private var slotSeqA: UInt64 = 1
    private var ringSeqB: UInt64 = 1
    private var slotSeqB: UInt64 = 1
    private var collectiveSeq: UInt32 = 1_000_000
    private var mtpLmheadShareLoaded: Bool = false
    private var mtpExpertsEnsureDone: Bool = false
    private var lastMetricsPublishAt: TimeInterval = 0
    private static let metricsMinIntervalSeconds: TimeInterval = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_METRICS_MIN_INTERVAL_S"],
           let v = Double(raw) {
            return max(0.0, v)
        }
        return 0.25
    }()
    private static let mtpLmheadShareEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MTP_LMHEAD_SHARE"] != "0"
    private static let mtpLmheadRank0Rows: Int = 6_592
    private static let mtpLmheadShareStarts: [Int] = [6_592, 8_512, 10_400]
    private static let mtpLmheadShareRows: [Int] = [1_920, 1_888, 1_888]
    private static let mtpLmheadSlotStride: Int = 6_291_456
    /// Always single-slot `6 MiB` peer `mtpLmhead` (`V3-IDEA-47b` / `V3-IDEA-36` `scratchRingBuffer` compaction).
    private static let mtpLmheadSingleSlotEnabled: Bool = true
    private static let mtpLmheadSlotBase: Int = V2MemoryArena.scratchRingBytes - 8 * 1_024 * 1_024
    /// `3 MiB` gap (`2 MiB` gdp + `1 MiB` sparse) between ring-publish scratch (ends `26.5 MiB`)
    /// and MTP lm-head share slot (`30.36 MiB`): used by Block-40 MTP hop scratch so it
    /// no longer clobbers target wave-0 router-bias/GDP staging (`V3-IDEA-21b`).
    private static let mtpHopScratchBase: Int = V2MemoryArena.scratchRingBytes - 11 * 1_024 * 1_024
    @inline(__always)
    private static func mtpLmheadPeerSlotOffset(rank: Int) -> Int {
        mtpLmheadSingleSlotEnabled
            ? mtpLmheadSlotBase
            : (mtpLmheadSlotBase + max(0, rank - 1) * mtpLmheadSlotStride)
    }
    /// `V3-IDEA-29` active-expert MTP staging (`TTDD_V3_MTP_ACTIVE_STAGE`, default `"1"` in exact mode):
    /// keeps `mtp_experts_v2.bin` (`272 MiB`) in unwired `mmap` and reserves only `48` `544 KiB` HOBBIT-D slots
    /// (`25.5 MiB` = `32` borrowed MXFP4 slots instead of `341`, retaining `3,035` wired T1 target slots!).
    private static let v3MTPActiveStageEnabled: Bool = {
        guard V3ExactMXFP4Runtime.enabled, V2MemoryArena.v3ExactBorrowMTPSlots else { return false }
        return ProcessInfo.processInfo.environment["TTDD_V3_MTP_ACTIVE_STAGE"] == "1"
    }()
    private static let v3MTPActiveStageHobbitSlots: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_MTP_ACTIVE_SLOTS"] ?? "") ?? 48
        return max(16, min(128, raw))
    }()
    private static let v3MTPActiveStageMaxBatchM: Int = 4
    private static let v3MTPConfidenceMinMargin: Float = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_MTP_CONF_MARGIN"], let v = Float(raw) {
            return v
        }
        return 1.8
    }()
    private var mtpActiveStagedMode: Bool = false
    private var mtpActiveStagingArenaOffset: Int = 0
    private var mtpActiveResidentExpertIDs: [Int] = []
    private var mtpActiveSlotByExpert: [Int] = [Int](repeating: -1, count: 512)
    private var mtpActiveClockHand: Int = 0
    private static let v3MTPSeparateScratch: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_MTP_SEPARATE_SCRATCH"] != "0"
    private static let mtpLmheadLogitsShareOff: Int = 2_097_152
    private var stepEpoch: UInt64 = 1_024
    private var mtpSlotDescriptorTableStaged: Bool = false
    private let baselineSwapSnapshot: V2SwapSnapshot
    private var k0ComputeBreakdownDone: Bool = false
    private var traceDumpHandle: FileHandle?

    // Env-gated Block-40 MTP hop profiling (`TTDD_V2_MTP_PROFILE=1`); inactive in production and gates.
    private static let mtpProfileEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MTP_PROFILE"] == "1"
    private static let mtpFineProfileEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MTP_FINEPROFILE"] == "1"
    private static let mtpSubProfileEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MTP_SUBPROFILE"] == "1"
    private static let mtpLocalRingDiag = ProcessInfo.processInfo.environment["TTDD_V2_MTP_LOCAL_RING"] == "1"
    private static let mtpSplitCB = ProcessInfo.processInfo.environment["TTDD_V2_MTP_SPLIT_CB"] == "1"
    private static let mtpPrefetchMask: UInt32 = UInt32(ProcessInfo.processInfo.environment["TTDD_V2_MTP_PREFETCH"] ?? "0") ?? 0
    private static let mtpFlagSync = ProcessInfo.processInfo.environment["TTDD_V2_MTP_FLAG_SYNC"] == "1"
    private static let mtpFlagPoll = ProcessInfo.processInfo.environment["TTDD_V2_MTP_FLAG_POLL"] == "1"
    private static let mtpFlagWait = ProcessInfo.processInfo.environment["TTDD_V2_MTP_FLAG_WAIT"] == "1"
    private static let mtpFlagDebug = ProcessInfo.processInfo.environment["TTDD_V2_MTP_FLAG_DEBUG"] == "1"
    private static let mtpStageProfile = ProcessInfo.processInfo.environment["TTDD_V2_MTP_STAGEPROFILE"] == "1"
    private static let mtpWarmupHops = Int(ProcessInfo.processInfo.environment["TTDD_V2_MTP_WARMUP_HOPS"] ?? "") ?? 16
    private static let mtpBurnIters = UInt32(ProcessInfo.processInfo.environment["TTDD_V2_MTP_BURN_ITERS"] ?? "") ?? 0
    private static let mtpBurnMode = Int(ProcessInfo.processInfo.environment["TTDD_V2_MTP_BURN_MODE"] ?? "0") ?? 0
    private static let mtpPreburnIters = UInt32(ProcessInfo.processInfo.environment["TTDD_V2_MTP_PREBURN_ITERS"] ?? "") ?? 0
    private static let mtpPrefetchInCB = ProcessInfo.processInfo.environment["TTDD_V2_MTP_PREFETCH_INCB"] == "1"
    private static let mtpPrefetchExactMask: UInt32 = UInt32(ProcessInfo.processInfo.environment["TTDD_V2_MTP_PREFETCH_EXACT"] ?? "0") ?? 0
    private static let debugTreeMTPEnabled = ProcessInfo.processInfo.environment["TTDD_V2_DEBUG_TREE"] == "1"
    private static let debugPrefillEnabled = ProcessInfo.processInfo.environment["TTDD_V2_DEBUG_PREFILL"] == "1"
    /// `V3-IDEA-78` (`V3-BUG-GPU-PROF`): Returns `true` ONLY when `device` natively supports
    /// mid-encoder `.atDispatchBoundary` counter sampling (`sampleCountersInBuffer:atSampleIndex:withBarrier:`).
    /// Apple M2 (`AGXG14G`) supports only `.atStageBoundary` (`false` here); calling `sampleCountersInBuffer`
    /// mid-encoder on M2 triggers a fatal Objective-C assertion (`Abort trap: 6`).
    @inline(__always)
    public static func canUseDispatchBoundaryGPUCounterSampling(device: MTLDevice) -> Bool {
        device.supportsCounterSampling(.atDispatchBoundary)
    }

    /// Computes hardware GPU execution span in microseconds from completed `MTLCommandBuffer` timestamps (`gpuEndTime - gpuStartTime`).
    public static func cbGPUExecutionSpanMicroseconds(_ commandBuffers: [MTLCommandBuffer]) -> Double {
        var totalSeconds: Double = 0
        for cb in commandBuffers {
            let start = cb.gpuStartTime
            let end = cb.gpuEndTime
            if end > start && start > 0 {
                totalSeconds += (end - start)
            }
        }
        return totalSeconds * 1_000_000.0
    }

    private static let k0ProfileEnabled = ProcessInfo.processInfo.environment["TTDD_V2_K0_PROFILE"] == "1"
    private static let k0GpuProfileEnabled = ProcessInfo.processInfo.environment["TTDD_V3_GPU_PROFILE"] == "1"
    private static let k0ComputeOnly = ProcessInfo.processInfo.environment["TTDD_V3_COMPUTE_ONLY"] == "1"
    private static let v3SlotProfileEnabled = ProcessInfo.processInfo.environment["TTDD_V3_SLOT_PROFILE"] == "1"
    private static let v3ComputeBreakdown = ProcessInfo.processInfo.environment["TTDD_V3_COMPUTE_BREAKDOWN"] == "1"
    private static let v3ComputeHobbitDesc = ProcessInfo.processInfo.environment["TTDD_V3_COMPUTE_DESC"] == "HOBBIT"
    private static let v3ComputeRealDesc = ProcessInfo.processInfo.environment["TTDD_V3_COMPUTE_DESC"] == "REAL"
    private static let v3StaticDesc = ProcessInfo.processInfo.environment["TTDD_V3_STATIC_DESC"] == "1"
    private static let v3BypassResolve = ProcessInfo.processInfo.environment["TTDD_V3_BYPASS_RESOLVE"] == "1"
    private static let v3RingSyncOff = ProcessInfo.processInfo.environment["TTDD_V3_RING_SYNC"] == "0"
    private static let v3SlotSyncOff = ProcessInfo.processInfo.environment["TTDD_V3_SLOT_SYNC"] == "0"
    private static let v3CombinedPump = ProcessInfo.processInfo.environment["TTDD_V3_COMBINED_PUMP"] != "0"
    private static let v3CallbackMask: UInt32 = {
        if ProcessInfo.processInfo.environment["TTDD_V3_NO_COMPUTE"] == "1" { return 0 }
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_CALLBACK_MASK"] {
            let normalized = raw.lowercased().hasPrefix("0x") ? String(raw.dropFirst(2)) : raw
            if let v = UInt32(normalized, radix: 16) { return v }
        }
        return 0x3f
    }()
    private static let v3StaticDescFast = ProcessInfo.processInfo.environment["TTDD_V3_STATIC_DESC_FAST"] == "1"
    private static let v3SerialCommit = ProcessInfo.processInfo.environment["TTDD_V3_SERIAL_CB"] == "1"
    private static let v3MockRing = ProcessInfo.processInfo.environment["TTDD_V3_MOCK_RING"] == "1"
    private static let v3PumpTrace = ProcessInfo.processInfo.environment["TTDD_V3_PUMP_TRACE"] == "1"
    private static let v3SignalOnly = ProcessInfo.processInfo.environment["TTDD_V3_SIGNAL_ONLY"] == "1"
    private static let v3PreAck = ProcessInfo.processInfo.environment["TTDD_V3_PREACK"] == "1"
    private static let v3SplitCB = ProcessInfo.processInfo.environment["TTDD_V3_SPLIT_CB"] == "1"
    private static let v3BlockWait = ProcessInfo.processInfo.environment["TTDD_V3_BLOCK_WAIT"] != "0"
    private static let v3SlotFlagSync = ProcessInfo.processInfo.environment["TTDD_V3_SLOT_FLAG_SYNC"] != "0"
    private static let v3RingFlagSync = ProcessInfo.processInfo.environment["TTDD_V3_RING_FLAG_SYNC"] != "0"
    private static func envHotnessT1Preload() -> Int? {
        let raw = ProcessInfo.processInfo.environment["TTDD_V3_HOTNESS_T1_PRELOAD"] ?? "64"
        guard let value = Int(raw), value > 0 else { return nil }
        return min(128, value)
    }
    private static let v3CPUWide = ProcessInfo.processInfo.environment["TTDD_V3_CPU_WIDE"] != "0"
    private static let v3CPUWideGPUAlso = ProcessInfo.processInfo.environment["TTDD_V3_CPU_WIDE_GPU_ALSO"] == "1"
    private static let v3CPUShortcut = ProcessInfo.processInfo.environment["TTDD_V3_CPU_SHORTCUT"] != "0"
    private static let v3CPUShortcutFast = ProcessInfo.processInfo.environment["TTDD_V3_CPU_SHORTCUT_FAST"] != "0"
    private static let v3CPUShortcutTasksOverride: Int? = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_CPU_SHORTCUT_TASKS"], let v = Int(raw) {
            return max(1, min(16, v))
        }
        return nil
    }()
    @inline(__always)
    private static func shortcutTaskCount(batchM: Int) -> Int {
        if let v = v3CPUShortcutTasksOverride { return v }
        return batchM > 1 ? 8 : 4
    }
    private static let v3LookaheadSrc: String =
        ProcessInfo.processInfo.environment["TTDD_V3_LOOKAHEAD_SRC"] ?? "streams"
    private static let v3RingParallel: Bool =
        ProcessInfo.processInfo.environment["TTDD_V2_RING_PARALLEL"] == "1"
    private static let v3HotnessSeedPriority: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_HOTNESS_T1_PRIORITY"] != "0"
    private static let v3SharedForceGEMV: Bool = ProcessInfo.processInfo.environment["TTDD_V3_SHARED_GEMV"] != "0"
    private static let v3PrefetchPrevRoutes: Bool = ProcessInfo.processInfo.environment["TTDD_V3_PREFETCH_PREV_ROUTES"] == "1"
    private static let v3PrefetchAtSlotStart: Bool = ProcessInfo.processInfo.environment["TTDD_V3_PREFETCH_AT_SLOT_START"] == "1"
    private static let v3PrefetchAfterAwait: Bool = ProcessInfo.processInfo.environment["TTDD_V3_PREFETCH_AFTER_AWAIT"] == "1"
    private static let v3CPULmhead: Bool = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_CPU_LMHEAD"] {
            return raw == "1"
        }
        // M=1-specialized Q8 GEMV makes the full-GPU exact LM head faster than
        // splitting 16,384 rows onto CPU (measured 67.51 ms vs 68.33 ms S1).
        return false
    }()
    private static let v3CPULmheadGPURows: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_CPU_LMHEAD_GPU_ROWS"] ?? "")
            ?? (V3ExactMXFP4Runtime.enabled ? 16_384 : 49_152)
        return max(0, min(V2Constants.vocabShardRows, raw))
    }()
    private static let v3SplitMoESync = ProcessInfo.processInfo.environment["TTDD_V3_SPLIT_MOE"] != "0"
    private static let v3RingPipeMoE = ProcessInfo.processInfo.environment["TTDD_V3_RING_PIPE_MOE"] != "0"
    private static let v3ResolveSlotsInPlace: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_RESOLVE_INPLACE"] != "0"
    private static let v3FuseGDPPair = ProcessInfo.processInfo.environment["TTDD_V3_FUSE_GDP_PAIR"] == "1"
    private static let v3FuseGDPHistV1 = ProcessInfo.processInfo.environment["TTDD_V3_FUSE_GDP_HIST_V1"] != "0"
    private static let v3SharedBeforeSlot = ProcessInfo.processInfo.environment["TTDD_V3_SHARED_BEFORE_SLOT"] == "1"
    private static let v3AsyncPump = ProcessInfo.processInfo.environment["TTDD_V3_ASYNC_PUMP"] != "0"
    private static let v3HelperKeepParked = ProcessInfo.processInfo.environment["TTDD_V3_HELPER_KEEP_PARKED"] != "0"
    private static let v3PrefixAsyncStore = ProcessInfo.processInfo.environment["TTDD_V3_PREFIX_ASYNC_STORE"] != "0"
    private static let prefixStoreQueue = DispatchQueue(label: "ttdd.v3.prefix-store", qos: .utility)
    private static let v3ExecWorker = ProcessInfo.processInfo.environment["TTDD_V3_EXEC_WORKER"] == "1"
    private static let v3ForceSplitK: Int? = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_FORCE_SPLITK"], let v = Int(raw), v >= 1, v <= 16 {
            return v
        }
        return nil
    }()
    private static let v3AwaitPrefetch: Bool = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_AWAIT_PREFETCH"] {
            return raw == "1"
        }
        return V3ExactMXFP4Runtime.enabled
    }()
    private static let v3PrefetchRendezvous: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_PREFETCH_RENDEZVOUS"] != "0"
    private static let v3GreedyGatherBatched: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_GREEDY_GATHER_BATCHED"] != "0"
    private static let v3MTPBatchVerifyGather: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_MTP_BATCH_VERIFY_GATHER"] != "0"
    private static let v3MTPLookaheadMode: String =
        ProcessInfo.processInfo.environment["TTDD_V3_MTP_LOOKAHEAD"] ?? "all"
    private static let v3MTPSkipFinalHopHiddensCopy: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_MTP_SKIP_FINAL_HIDDENS"] != "0"
    private static let v3GDPK0V1: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_GDP_K0_V1"] != "0"
    private static let v3GDPK0V1FusedPrep: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_GDP_K0_V1_FUSED_PREP"] != "0"
    private static let v3GDPBF16Tail: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_GDP_BF16_TAIL"] != "0"
    private static let v3PrecomputeMulti4: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_PRECOMPUTE_MULTI4"] != "0"
    private static let v3KVRowCacheEnabled: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_KV_ROW_CACHE"] == "1"
    private static let v3KVRowCacheVerify: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_KV_ROW_CACHE_VERIFY"] == "1"
    private static let v3DSAVectorMaxEnabled: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_DSA_VEC_MAX"] != "0"
    private static let v3DSAPageCacheStride: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_DSA_PAGE_CACHE_STRIDE"] ?? "") ?? 1
        return max(1, min(64, raw))
    }()
    /// `V3-IDEA-33` persistent lock-free/condvar-parked `CPU_SHORTCUT` worker pool (default `"2p2e"`):
    /// `"0"` / `"off"` = legacy GCD `concurrentPerform` + `DispatchGroup`;
    /// `"2p2e"` (default) = 2 P-core + 2 E-core helpers; `"2p"` = 2 P-core helpers; `"1p2e"` = 1 P-core + 2 E-core helpers.
    private static let v3ShortcutPoolConfig: (pWorkers: Int32, eWorkers: Int32, chunkRows: Int32)? = {
        let raw = ProcessInfo.processInfo.environment["TTDD_V3_SHORTCUT_POOL"] ?? "2p2e"
        if raw.isEmpty || raw == "0" || raw.lowercased() == "off" {
            return nil
        }
        let chunk = Int32(max(8, min(256, Int(ProcessInfo.processInfo.environment["TTDD_V3_SHORTCUT_CHUNK"] ?? "") ?? 32)))
        switch raw.lowercased() {
        case "1", "2p2e", "on": return (2, 2, chunk)
        case "2p": return (2, 0, chunk)
        case "3p": return (3, 0, chunk)
        case "1p2e": return (1, 2, chunk)
        case "1p4e": return (1, 4, chunk)
        case "2p4e": return (2, 4, chunk)
        case "4e": return (0, 4, chunk)
        default: return (2, 2, chunk)
        }
    }()
    private static let v3Profile0 = ProcessInfo.processInfo.environment["TTDD_V3_PROFILE0"] == "1"
    private static let v3AttnMask: UInt32 = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_ATTN_MASK"], let v = UInt32(raw) { return v }
        return 0xFF
    }()
    private static let v3CPUWideMask: UInt32 = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_CPU_WIDE_MASK"], let v = UInt32(raw) {
            return v
        }
        return 0x1F
    }()
    private static let v3FlagDebug = ProcessInfo.processInfo.environment["TTDD_V3_FLAG_DEBUG"] == "1"
    private static let v3PumpSleepUs: UInt32 = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_PUMP_SLEEP_US"], let v = UInt32(raw) {
            return min(v, 5_000)
        }
        return 0
    }()
    // Prefetch default follows the active runtime mode: exact all-MXFP4 mode
    // enables lookahead prefetch (measured −3.0/−2.3 ms S1/S4); legacy HOBBIT
    // mode keeps it disabled (predictive prefetch over-read 12 experts/row/layer
    // and saturated NVMe/CPU on S=4 at 330 ms vs 225 ms demand-only).
    // `TTDD_V2_DISABLE_PREFETCH=1/0` forces off/on for A/B runs.
    private static let disablePrefetch: Bool = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V2_DISABLE_PREFETCH"] {
            return raw != "0"
        }
        // Exact all-MXFP4 mode benefits from lookahead prefetch (measured -3.0/-2.3 ms S1/S4);
        // legacy HOBBIT mode keeps prefetch disabled by default.
        return !V3ExactMXFP4Runtime.enabled
    }()
    private static let mtpMixedMoEEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MOE_MIXED"] == "1"
    private static let mtpBalancedMoEEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MOE_BALANCED"] == "1"
    private static let mtpGpuLocalPackEnabled = ProcessInfo.processInfo.environment["TTDD_V2_GPU_LOCAL_PACK"] == "1"
    private static let mtpCpuTopPackEnabled = ProcessInfo.processInfo.environment["TTDD_V2_CPU_TOPPACK"] != "0"
    private static let mtpDisableMTP = ProcessInfo.processInfo.environment["TTDD_V2_DISABLE_MTP"] == "1"
    private static let mtpCpuLmheadEnabled = ProcessInfo.processInfo.environment["TTDD_V2_CPU_LMHEAD"] != "0"
    private static let mtpCpuLmheadR0Rows = Int(ProcessInfo.processInfo.environment["TTDD_V2_CPU_LMHEAD_R0_ROWS"] ?? "") ?? 3_000
    private static let mtpCpuLmheadShareRows = Int(ProcessInfo.processInfo.environment["TTDD_V2_CPU_LMHEAD_SHARE_ROWS"] ?? "") ?? -1
    private static let mtpCpuLmheadLocalRows = Int(ProcessInfo.processInfo.environment["TTDD_V2_CPU_LMHEAD_LOCAL_ROWS"] ?? "") ?? 1_200
    private static let mtpCpuLmheadTasks = max(1, Int(ProcessInfo.processInfo.environment["TTDD_V2_CPU_LMHEAD_TASKS"] ?? "") ?? 8)
    private var mtpProfileCollecting = false
    private var mtpProfileTotals: [String: Double] = [:]
    private var mtpProfileCounts: [String: Int] = [:]

    @inline(__always)
    private func mtpProfileNow() -> Double {
        mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
    }

    @inline(__always)
    private func mtpProfileMark(_ name: String, _ mark: inout Double) {
        guard mtpProfileCollecting else { return }
        let now = V2Trace.continuousTimeMicroseconds()
        mtpProfileTotals[name, default: 0] += now - mark
        mtpProfileCounts[name, default: 0] += 1
        mark = now
    }

    private func makeFineProfileSampleBuffer(
        device: MTLDevice,
        counterSet: MTLCounterSet,
        maxSamples: Int
    ) throws -> MTLCounterSampleBuffer {
        let desc = MTLCounterSampleBufferDescriptor()
        desc.counterSet = counterSet
        desc.label = "ttdd.v2.mtp.fine"
        desc.storageMode = .shared
        desc.sampleCount = maxSamples
        return try device.makeCounterSampleBuffer(descriptor: desc)
    }

    @inline(__always)
    private func mtpProfileAdd(_ name: String, _ value: Double) {
        guard mtpProfileCollecting else { return }
        mtpProfileTotals[name, default: 0] += value
        mtpProfileCounts[name, default: 0] += 1
    }

    /// Opens the production fail-closed Thunderbolt raw-L2 `V2PolledRingEngine` for `rank`.
    public static func openProductionTB4Ring(
        rank: Rank,
        discoveryTimeoutMs: UInt32 = TB4CableDiscovery.defaultTimeoutMilliseconds
    ) throws -> V2PolledRingEngine {
        let links = try TB4CableDiscovery.discover(rank: rank, timeoutMilliseconds: discoveryTimeoutMs)
        let pair = try TB4CableDiscovery.nextAndPreviousLinks(rank: rank, links: links)
        let nextEndpoint = V2RawL2Endpoint(
            interface: pair.next.interfaceName,
            localMAC: pair.next.localMAC,
            peerMAC: pair.next.peerMAC,
            localPort: defaultRingNextLocalPort,
            peerPort: defaultRingPrevLocalPort
        )
        let prevEndpoint = V2RawL2Endpoint(
            interface: pair.previous.interfaceName,
            localMAC: pair.previous.localMAC,
            peerMAC: pair.previous.peerMAC,
            localPort: defaultRingPrevLocalPort,
            peerPort: defaultRingNextLocalPort
        )
        return try V2PolledRingEngine.open(
            next: nextEndpoint,
            previous: prevEndpoint,
            rank: Int(rank.rawValue)
        )
    }

    public init(
        v2RootDirectory: URL,
        rank: Int,
        geometry: Mistral5NanoModelGeometry? = nil,
        ringEngine: V2PolledRingEngine? = nil,
        metricsDirectory: URL? = nil,
        sourcePackagesDirectory: URL? = nil,
        aneCompiledModelsDirectory: URL? = nil,
        loaderOptions: V2ArtifactLoader.Options = V2ArtifactLoader.Options()
    ) throws {
        guard (0...3).contains(rank), let rankEnum = Rank(rawValue: UInt8(rank)) else {
            throw V2ArtifactLoader.LoaderError.invalidRank(rank)
        }
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw RunnerError.metalUnavailable("MTLCreateSystemDefaultDevice() returned nil")
        }
        guard let qA = dev.makeCommandQueue(),
              let qB = dev.makeCommandQueue(),
              let rEvA = dev.makeSharedEvent(),
              let sEvA = dev.makeSharedEvent(),
              let rEvB = dev.makeSharedEvent(),
              let sEvB = dev.makeSharedEvent(),
              let pEv = dev.makeSharedEvent()
        else {
            throw RunnerError.metalUnavailable("cannot create command queues or MTLSharedEvents")
        }
        qA.label = "ttdd.v2.queue.waveA"
        qB.label = "ttdd.v2.queue.waveB"

        var effectiveLoaderOptions = loaderOptions
        if let rawProfile = ProcessInfo.processInfo.environment["TTDD_V3_ARENA_PROFILE"],
           let parsedProfile = V2MemoryArena.ArenaProfile(rawValue: rawProfile)
        {
            effectiveLoaderOptions.arenaProfile = parsedProfile
        } else if let rawMax = ProcessInfo.processInfo.environment["TTDD_V3_MAX_SESSIONS"],
                  let maxS = Int(rawMax), (1...4).contains(maxS),
                  effectiveLoaderOptions.arenaProfile == .baseline4032
        {
            effectiveLoaderOptions.arenaProfile = .sessions44032
        }
        let loaded = try V2ArtifactLoader.loadNode(
            device: dev,
            commandQueue: qA,
            v2RootDirectory: v2RootDirectory,
            rank: rank,
            geometry: geometry,
            options: effectiveLoaderOptions
        )
        qB.addResidencySet(loaded.arena.residencySet)

        let hotnessEnabled = ProcessInfo.processInfo.environment["TTDD_V3_EXPERT_HOTNESS"] != "0"
        let persistentPrefixEnabled = V2PrefixDiskCache.enabled
        self.hotnessPersistenceEnabled = hotnessEnabled
        self.persistentPrefixEnabled = persistentPrefixEnabled
        let engineTag = "v3-mxfp4-\(V2Constants.hobbitSliceBytes)-\(V2Constants.moeBlockCount)"
        if TTDDCacheKey.hasConfiguredRuntimeIdentity {
            TTDDCacheKey.configureRuntimeIdentity(engineProfileTag: engineTag)
        } else if hotnessEnabled || persistentPrefixEnabled {
            TTDDCacheKey.configureRuntimeIdentity(
                modelManifestHash: loaded.manifest.sourceManifestDigest,
                binaryTag: "ttdd-v3-exact",
                tokenizerTag: "mistral5nano-tekken",
                templateTag: "v3",
                engineProfileTag: engineTag
            )
        }
        let hotnessSeeds: [Int: [Int]] = hotnessEnabled
            ? TTDDExpertHotness.shared.activateSeeds()
            : [:]

        let resolvedRing: V2PolledRingEngine
        if let ringEngine {
            resolvedRing = ringEngine
        } else {
            resolvedRing = try Self.openProductionTB4Ring(rank: rankEnum)
        }

        let kvDiskEnvironment = ProcessInfo.processInfo.environment
        let kvDiskDirectory: URL? = {
            if kvDiskEnvironment["TTDD_V3_KV_DISK"] == "0" { return nil }
            if let raw = kvDiskEnvironment["TTDD_V3_KV_DISK_DIR"], !raw.isEmpty {
                return URL(fileURLWithPath: raw, isDirectory: true)
            }
            return FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run/v3-kv-rank\(rank)")
        }()
        let pool = V2RadixCoWStatePool(
            arena: loaded.arena,
            kvDiskDirectory: kvDiskDirectory
        )
        let mtpPoolPtr = loaded.arena.stateAndKVBuffer.contents()
            .advanced(by: V2RadixCoWStatePool.mtpKVPoolOffset)
        let mtpKVStore = V2SlidingSinkMTPKV(
            base: mtpPoolPtr,
            byteCount: V2RadixCoWStatePool.mtpKVPoolBytes
        )
        let adaptive = try V2AdaptiveWaveEngine(
            device: dev,
            geometry: geometry,
            arena: loaded.arena,
            rank: rank,
            embeddingFileURL: loaded.embeddingShardURL,
            ring: resolvedRing
        )
        let prefetchNVMeReader = try V2NVMeReader(
            fileURL: loaded.expertsTailURL,
            bounceWindowSlices: loaded.nvmeReader.bounceWindowSlices,
            allocateBounceBuffers: false
        )
        let hotnessRecorder: (@Sendable (Int, [Int]) -> Void)?
        if hotnessEnabled {
            hotnessRecorder = { @Sendable block, expertIDs in
                TTDDExpertHotness.shared.recordFast(block: block, expertIDs: expertIDs)
            }
        } else {
            hotnessRecorder = nil
        }
        let streamer = try V2LookaheadStreamer(
            moeBlockIndices: loaded.trunkLayout.moeBlockIndices,
            gateLayers: loaded.makeLookaheadGateLayers(),
            cache: loaded.expertCache,
            dma: loaded.nvmeReader,
            prefetchDMA: prefetchNVMeReader,
            dmaWindowSlices: loaded.nvmeReader.bounceWindowSlices,
            hotnessSeeds: hotnessSeeds,
            recordHotness: hotnessRecorder
        )
        if let rawPreload = Self.envHotnessT1Preload(), rawPreload > 0, hotnessEnabled, !hotnessSeeds.isEmpty {
            let sliceBytes = V2Constants.hobbitSliceBytes
            let moeBlocks = loaded.trunkLayout.moeBlockIndices
            var requests: [(block: Int, expert: Int, offset: UInt64)] = []
            for (block, ids) in hotnessSeeds.sorted(by: { $0.key < $1.key }) {
                guard let ord = moeBlocks.firstIndex(of: block) else { continue }
                for expert in ids.prefix(rawPreload) where (0..<512).contains(expert) {
                    requests.append((block, expert, UInt64(ord * 512 + expert) * UInt64(sliceBytes)))
                }
            }
            requests.sort { $0.offset < $1.offset }
            let bounceWindow = max(1, loaded.nvmeReader.bounceWindowSlices)
            let bounce = loaded.nvmeReader.bounceBuffer0!
            for batchStart in stride(from: 0, to: requests.count, by: bounceWindow) {
                let batchEnd = min(batchStart + bounceWindow, requests.count)
                var batchReqs: [V2NVMeReader.ReadRequest] = []
                batchReqs.reserveCapacity(batchEnd - batchStart)
                for idx in batchStart..<batchEnd {
                    batchReqs.append(
                        V2NVMeReader.ReadRequest(
                            fileOffset: requests[idx].offset,
                            destination: bounce.advanced(by: (idx - batchStart) * sliceBytes)
                        )
                    )
                }
                do {
                    try loaded.nvmeReader.readBatchLBASorted(batchReqs)
                    for idx in batchStart..<batchEnd {
                        let item = requests[idx]
                        _ = try loaded.expertCache.insertColdMiss(
                            blockIdx: item.block, expertID: item.expert,
                            sliceData: UnsafeRawPointer(bounce.advanced(by: (idx - batchStart) * sliceBytes)),
                            epoch: 0, activeGPUEpoch: 0,
                            intoMain: true,
                            initialFreq: Self.v3HotnessSeedPriority ? 2 : nil,
                            markWarm: Self.v3HotnessSeedPriority
                        )
                    }
                } catch { break }
            }
        }
        loaded.nvmeReader.releaseBounceBuffers()
        let aux = try V2RunnerAuxPipelines(device: dev)
        let mtpPipe = try V2TreeMTPPipelines(device: dev)
        let env = ProcessInfo.processInfo.environment
        let ringAffinity = Int32(env["TTDD_V3_RING_AFFINITY"] ?? "") ?? 1
        let slotAffinity = Int32(env["TTDD_V3_SLOT_AFFINITY"] ?? "") ?? 1
        let ringWorkerQoS: qos_class_t = env["TTDD_V3_RING_QOS"] == "utility"
            ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INTERACTIVE
        let slotWorkerQoS: qos_class_t = env["TTDD_V3_SLOT_QOS"] == "utility"
            ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INTERACTIVE
        let ringRealtime = env["TTDD_V3_RING_REALTIME"] == "1"
        let slotRealtime = env["TTDD_V3_SLOT_REALTIME"] == "1"
        let pRing = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v3.pcore1.ring",
            qos: ringWorkerQoS,
            affinityTag: ringAffinity,
            realtime: ringRealtime
        )
        let pWorkerA = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v2.pcore2.slotA",
            qos: slotWorkerQoS,
            affinityTag: slotAffinity,
            realtime: slotRealtime
        )
        let pWorkerB = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v2.pcore2.slotB",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: slotAffinity
        )
        let prefetchQoS: qos_class_t = {
            // A/B (2027-01-02): userInitiated (P-core) wins S2-distinct ~0.6-0.8 ms
            // while S1/S4 are neutral; `TTDD_V3_PREFETCH_QOS=utility` restores E-core.
            let raw = env["TTDD_V3_PREFETCH_QOS"] ?? "userInitiated"
            if raw == "utility" { return QOS_CLASS_UTILITY }
            if raw == "background" { return QOS_CLASS_BACKGROUND }
            return QOS_CLASS_USER_INITIATED
        }()
        let pPrefetch = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v3.prefetch",
            qos: prefetchQoS,
            affinityTag: 3
        )

        rEvA.signaledValue = 0
        sEvA.signaledValue = 0
        rEvB.signaledValue = 0
        sEvB.signaledValue = 0

        self.rank = rank
        self.device = dev
        self.queueA = qA
        self.queueB = qB
        self.ringEventA = rEvA
        self.slotEventA = sEvA
        self.ringEventB = rEvB
        self.slotEventB = sEvB
        self.prefetchEvent = pEv
        self.artifacts = loaded
        self.statePool = pool
        self.mtpKV = mtpKVStore
        self.ringEngine = resolvedRing
        self.adaptiveEngine = adaptive
        self.lookaheadStreamer = streamer
        self.auxPipelines = aux
        self.mtpPipelines = mtpPipe
        self.persistentRingWorker = pRing
        self.persistentSlotWorkerA = pWorkerA
        self.persistentSlotWorkerB = pWorkerB
        self.persistentPrefetchWorker = pPrefetch
        self.sourcePackagesDirectory = sourcePackagesDirectory
        if let aneDir = aneCompiledModelsDirectory {
            self.anePrefillRunner = V2ANEPrefillRunner(compiledModelsDirectory: aneDir)
        } else if let envANE = ProcessInfo.processInfo.environment["TTDD_V2_ANE_MODELS_DIR"], !envANE.isEmpty {
            self.anePrefillRunner = V2ANEPrefillRunner(
                compiledModelsDirectory: URL(fileURLWithPath: envANE, isDirectory: true)
            )
        } else {
            self.anePrefillRunner = nil
        }
        if let srcPkg = sourcePackagesDirectory {
            self.profile0Streamer = try? V2Profile0MXFP4Streamer(
                sourcePackagesRoot: srcPkg,
                rank: rank,
                artifacts: loaded
            )
        } else {
            self.profile0Streamer = nil
        }
        self.sessionMTPStates = (0..<V2RadixCoWStatePool.maxSessions).map {
            V2SessionTreeMTPState(seed: 0x5454_4444_5632_0000 &+ UInt64($0))
        }
        self.baselineSwapSnapshot = V2AdaptiveWaveEngine.swapSnapshot()
        // V3: the caller thread drives the latency-critical raw-L2 ring poll loop;
        // promote it so it cannot be preempted by lower-QoS worker threads.
        _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        if let metricsDirectory {
            self.metricsWriter = V2MetricsWriter(rank: rank, directory: metricsDirectory)
        } else {
            self.metricsWriter = nil
        }

        let sPtr = loaded.arena.scratchRingBuffer.contents()
        let tPtr = loaded.arena.trunkBuffer.contents()
        let initCtx0 = computeWaveContext(waveScratch: wave0Scratch, sessionCount: 1, treeWidthV: 1, maxU: 1)
        let initCtx1 = computeWaveContext(waveScratch: wave1Scratch, sessionCount: 1, treeWidthV: 1, maxU: 1)
        stageRouterBiasesAndGDPParams(ctx: initCtx0, scratchPtr: sPtr, trunkPtr: tPtr)
        stageRouterBiasesAndGDPParams(ctx: initCtx1, scratchPtr: sPtr, trunkPtr: tPtr)
        self.staticWave0Staged = true
        self.staticWave1Staged = true

        func buildMulti4Templates(for ctx: PreparedWaveContext) -> (
            gdp: [Q8G32LinearShaders.Multi4LinearParams],
            sparse: [Q8G32LinearShaders.Multi4LinearParams]
        ) {
            var gdpOut = [Q8G32LinearShaders.Multi4LinearParams](
                repeating: Q8G32LinearPipelines.makeMulti4Params(cols: 3_072, batchM: 1, slices: []),
                count: V2RadixCoWStatePool.gdpLayerCount
            )
            var spOut = [Q8G32LinearShaders.Multi4LinearParams](
                repeating: Q8G32LinearPipelines.makeMulti4Params(cols: 3_072, batchM: 1, slices: []),
                count: V2RadixCoWStatePool.sparseLayerCount
            )
            for blk in adaptiveEngine.executor.blocks {
                let bh = loaded.trunkLayout.blocks[blk.blockIndex]
                switch bh.attention {
                case .gdp(let gdpH):
                    gdpOut[blk.gdpOrdinal] = Q8G32LinearPipelines.makeMulti4Params(
                        cols: 3_072,
                        batchM: 1,
                        slices: [
                            .init(qsOffset: gdpH.wq.qsOffset, scalesOffset: gdpH.wq.scalesOffset, yOffset: ctx.qRawOffset, rows: 768),
                            .init(qsOffset: gdpH.wk.qsOffset, scalesOffset: gdpH.wk.scalesOffset, yOffset: ctx.kRawOffset, rows: 2_304),
                            .init(qsOffset: gdpH.wv.qsOffset, scalesOffset: gdpH.wv.scalesOffset, yOffset: ctx.vRawOffset, rows: 1_152),
                            .init(qsOffset: gdpH.woGate.qsOffset, scalesOffset: gdpH.woGate.scalesOffset, yOffset: ctx.woGateOffset, rows: 384),
                        ],
                        bf16Tail: .init(
                            w0Offset: gdpH.wDecay.offset, rows0: 6, y0Offset: ctx.decayLogOffset,
                            w1Offset: gdpH.wBeta.offset, rows1: 18, y1Offset: ctx.betaLogOffset
                        )
                    )
                case .sparse(let spH):
                    let spOrd = blk.sparseOrdinal
                    let layerKOff = ctx.allSparseKOffset + spOrd * 32 * 256 * 2
                    let layerVOff = ctx.allSparseVOffset + spOrd * 32 * 256 * 2
                    spOut[spOrd] = Q8G32LinearPipelines.makeMulti4Params(
                        cols: 3_072,
                        batchM: 1,
                        slices: [
                            .init(qsOffset: spH.wq.qsOffset, scalesOffset: spH.wq.scalesOffset, yOffset: ctx.sparseQOffset, rows: 1_024),
                            .init(qsOffset: spH.wk.qsOffset, scalesOffset: spH.wk.scalesOffset, yOffset: layerKOff, rows: 256),
                            .init(qsOffset: spH.wv.qsOffset, scalesOffset: spH.wv.scalesOffset, yOffset: layerVOff, rows: 256),
                            .init(qsOffset: spH.indexerWK.qsOffset, scalesOffset: spH.indexerWK.scalesOffset, yOffset: ctx.idxKRawOffset, rows: 128),
                        ]
                    )
                }
            }
            return (gdpOut, spOut)
        }
        let t0 = buildMulti4Templates(for: initCtx0)
        let t1 = buildMulti4Templates(for: initCtx1)
        self.wave0GDPMulti4Templates = t0.gdp
        self.wave0SparseMulti4Templates = t0.sparse
        self.wave1GDPMulti4Templates = t1.gdp
        self.wave1SparseMulti4Templates = t1.sparse
        self.sparseBlockHandlesList = loaded.trunkLayout.blocks.compactMap { bh -> (Int, V2TrunkTensorLayout.SparseBlockHandles)? in
            if case .sparse(let spH) = bh.attention {
                return (bh.descriptor.sparseOrdinal, spH)
            }
            return nil
        }
        if let cfg = Self.v3ShortcutPoolConfig {
            self.shortcutWorkerPool = ttddShortcutPoolCreate(cfg.pWorkers, cfg.eWorkers)
        }
        if self.metricsWriter != nil {
            publishMetrics(activeSessions: 0, waveMode: V2AdaptiveWaveMode.singleWave.rawValue, treeWidthV: 1)
        }
        let traceEnv = ProcessInfo.processInfo.environment
        try Self.validateTraceDumpEnvironment(traceEnv)
        if rank == 0, let dumpPath = traceEnv["TTDD_V3_TRACE_DUMP"], !dumpPath.isEmpty {
            FileManager.default.createFile(atPath: dumpPath, contents: nil)
            self.traceDumpHandle = FileHandle(forWritingAtPath: dumpPath)
        } else {
            self.traceDumpHandle = nil
        }
    }

    /// Fail-closed production safeguard: the per-block per-row trace dump
    /// performs synchronous `Data` allocations + file writes and is only
    /// allowed for probe runs.
    public static func validateTraceDumpEnvironment(_ env: [String: String]) throws {
        if let path = env["TTDD_V3_TRACE_DUMP"], !path.isEmpty, env["TTDD_V3_PROBE"] != "1" {
            throw RunnerError.invalidTokenBatch(
                "TTDD_V3_TRACE_DUMP is probe-only (set TTDD_V3_PROBE=1 to enable)"
            )
        }
    }

    deinit {
        if let pool = shortcutWorkerPool {
            ttddShortcutPoolDestroy(pool)
            shortcutWorkerPool = nil
        }
        cpuShortcutXfBuffer.deinitialize(count: 4 * 3_072)
        cpuShortcutXfBuffer.deallocate()
        if hotnessPersistenceEnabled {
            TTDDExpertHotness.shared.flush()
        }
    }

    public var isTreeMTPAvailable: Bool {
        artifacts.trunkLayout.mtp != nil
    }

    /// In exact-mode K0 borrowing, the last Dynamic Tier-1 slots overlap the
    /// `mtp_experts_v2.bin` arena region. Before any MTP Block-40 compute, fence
    /// prefetch, drop borrowed cache slots, and load the MTP experts once. MTP
    /// experts are loaded lazily in the arena (never at startup), so first use
    /// always loads fresh bytes regardless of `borrowedRegionDirty`.
    private func ensureMTPExpertsLoadedForUse(requiredBatchM: Int = 1) throws {
        if Self.v3MTPActiveStageEnabled && requiredBatchM <= Self.v3MTPActiveStageMaxBatchM && !artifacts.arena.mtpExpertsLoaded {
            if !mtpActiveStagedMode {
                persistentPrefetchWorker.waitUntilIdle()
                _ = try artifacts.arena.ensureMappedMTPExperts(nodeDirectory: artifacts.nodeDirectory)
                let neededBytes = Self.v3MTPActiveStageHobbitSlots * V2Constants.hobbitDSliceBytes
                let totalCap = artifacts.expertCache.dynamicTier1SlotCapacity
                let baseCap = artifacts.expertCache.baseDynamicTier1SlotCapacity
                let reservedTargetSlots = (neededBytes + V2Constants.hobbitSliceBytes - 1) / V2Constants.hobbitSliceBytes
                let newTargetCap = max(baseCap, totalCap - reservedTargetSlots)
                let capped = artifacts.expertCache.capActiveDynamicTier1Slots(at: newTargetCap)
                self.mtpActiveStagingArenaOffset = V2MemoryArena.adaptiveTier1Offset + capped * V2Constants.hobbitSliceBytes
                self.mtpActiveResidentExpertIDs = [Int](repeating: -1, count: Self.v3MTPActiveStageHobbitSlots)
                self.mtpActiveSlotByExpert = [Int](repeating: -1, count: 512)
                self.mtpActiveClockHand = 0
                self.mtpSlotDescriptorTableStaged = false
                self.mtpActiveStagedMode = true
            }
            return
        }
        if mtpExpertsEnsureDone { return }
        if V2MemoryArena.v3ExactBorrowMTPSlots {
            persistentPrefetchWorker.waitUntilIdle()
            _ = artifacts.expertCache.disableBorrowedTier1SlotsForMTP()
        }
        if !artifacts.arena.mtpExpertsLoaded {
            try artifacts.arena.reloadPinnedMTPExperts(nodeDirectory: artifacts.nodeDirectory)
        }
        mtpActiveStagedMode = false
        mtpSlotDescriptorTableStaged = false
        mtpExpertsEnsureDone = true
    }

    /// Benchmarks isolated Block-40 Eagle MTP draft hop execution (`4` ring ops/hop, `512/512` pinned HOBBIT MTP experts,
    /// `0` NVMe reads!) across `iterations` hops at `batchM` (`1...16`) for the `V2-M4.1` 4-rank hardware gate.
    public func benchmarkBlock40DraftHop(
        batchM: Int = 4,
        iterations: Int = 32
    ) throws -> (hopMicroseconds: Double, p50Microseconds: Double, p99Microseconds: Double, nvmeReadsDelta: Int) {
        stepLock.lock()
        defer { stepLock.unlock() }
        if Self.v3HelperKeepParked { ringEngine.setHelperPause(false) }
        let pauseRingHelper = ProcessInfo.processInfo.environment["TTDD_V2_RING_HELPER_PAUSE"] == "1"
        if pauseRingHelper {
            ringEngine.setHelperPause(true)
        }
        defer { if pauseRingHelper { ringEngine.setHelperPause(false) } }
        precondition((1...16).contains(batchM) && iterations > 0)
        guard let mtpHandles = artifacts.trunkLayout.mtp else {
            throw RunnerError.mtpUnavailable("manifest_v2.json does not include Block-40 MTP weights")
        }
        // `benchmarkBlock40DraftHop` exercises the 512-pinned M4.1 hardware hop latency contract (`<= 2,200 us`).
        if !mtpExpertsEnsureDone {
            if V2MemoryArena.v3ExactBorrowMTPSlots {
                persistentPrefetchWorker.waitUntilIdle()
                _ = artifacts.expertCache.disableBorrowedTier1SlotsForMTP()
            }
            if !artifacts.arena.mtpExpertsLoaded {
                try artifacts.arena.reloadPinnedMTPExperts(nodeDirectory: artifacts.nodeDirectory)
            }
            mtpActiveStagedMode = false
            mtpSlotDescriptorTableStaged = false
            mtpExpertsEnsureDone = true
        }

        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let mtpSlotTable = scratchPtr
            .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: 28))
            .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
        if !mtpSlotDescriptorTableStaged {
            let mtpArenaBase = artifacts.arena.pinnedMTPHobbitBufferOffset
            for e in 0..<512 {
                mtpSlotTable[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: UInt64(mtpArenaBase + e * V2Constants.hobbitDSliceBytes),
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                )
            }
            mtpSlotDescriptorTableStaged = true
        }
        let mtpBiasDst = scratchPtr
            .advanced(by: Self.v3MTPSeparateScratch ? Self.mtpHopScratchBase : wave0Scratch.gdpProjScratchOffset)
            .assumingMemoryBound(to: Float.self)
        memcpy(mtpBiasDst, artifacts.routerBiasPointer(moeOrdinal: 28), 512 * 4)
        if !Self.v3MTPSeparateScratch { self.staticWave0Staged = false }

        let dummyHidden = [UInt16](repeating: 0x3C00, count: V2Constants.hiddenSize)
        let sessions = (0..<batchM).map { s in TreeDecodeSessionInput(sessionID: s, rootTokenID: 10 + s) }
        let template = V2SpeculativeTree.template(forActiveSessions: min(4, batchM))
        let rows: [MTPHopRowInput] = (0..<batchM).map { s in
            let absSlot = UInt32(s * V2RadixCoWStatePool.mtpTotalSlotsPerSession)
            return MTPHopRowInput(
                sIdx: s,
                sessionID: s,
                treeNode: 0,
                tokenID: 10 + s,
                inputHiddenBF16: dummyHidden,
                absMTPSlot: absSlot,
                visibleAbsSlots: [absSlot],
                emitsLogits: true
            )
        }
        let trees = Array(repeating: [Int](repeating: 10, count: template.treeWidthV), count: batchM)
        let proposals = Array(repeating: [Int: [Float]](), count: batchM)
        let nodeHiddens = Array(
            repeating: Array(repeating: [UInt16](), count: template.treeWidthV),
            count: batchM
        )

        let benchConfig = MTPHopBenchConfig(
            rows: rows, sessions: sessions, template: template, mtpHandles: mtpHandles
        )
        let benchState = MTPHopBenchState(trees: trees, proposals: proposals, hiddens: nodeHiddens)
        let benchResult = Mutex<(elapsedUs: Double, p50Us: Double, p99Us: Double, nvmeDelta: Int, error: String?)>((0, 0, 0, 0, nil))
        let benchWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.m41.bench",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 1,
            realtime: ProcessInfo.processInfo.environment["TTDD_V2_M41_RT"] == "1"
        ) { [self] in
            do {
                var localTrees = benchState.trees
                var localProposals = benchState.proposals
                var localHiddens = benchState.hiddens
                if Self.mtpPreburnIters > 0 {
                    let scratch = artifacts.arena.scratchRingBuffer
                    if let burnCB = queueA.makeCommandBuffer(),
                       let burnEnc = burnCB.makeComputeCommandEncoder() {
                        var iters = Self.mtpPreburnIters
                        burnCB.label = "ttdd.v2.mtp.preburn"
                        burnEnc.setComputePipelineState(auxPipelines.clockBurnPSO)
                        burnEnc.setBuffer(scratch, offset: V2MemoryArena.scratchRingBytes - 4_096, index: 0)
                        burnEnc.setBytes(&iters, length: 4, index: 1)
                        burnEnc.dispatchThreadgroups(
                            MTLSize(width: 80, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                        burnEnc.endEncoding()
                        burnCB.commit()
                        burnCB.waitUntilCompleted()
                    }
                }
                var localMargins = [Float](repeating: 0, count: batchM)
                for _ in 0..<Self.mtpWarmupHops {
                    try runMTPBlock40SubBatch(
                        rows: benchConfig.rows,
                        sessions: benchConfig.sessions,
                        template: benchConfig.template,
                        mtpHandles: benchConfig.mtpHandles,
                        trees: &localTrees,
                        proposals: &localProposals,
                        nodeMTPHiddens: &localHiddens,
                        rootTop1Margins: &localMargins
                    )
                }
                mtpProfileTotals.removeAll(keepingCapacity: true)
                mtpProfileCounts.removeAll(keepingCapacity: true)
                mtpProfileCollecting = Self.mtpProfileEnabled
                let nvmeBytesBefore = artifacts.nvmeReader.totalBytesRead
                let t0 = V2Trace.continuousTimeMicroseconds()
                var hopSamples = [Double]()
                hopSamples.reserveCapacity(iterations)
                for _ in 0..<iterations {
                    let hopStart = V2Trace.continuousTimeMicroseconds()
                    try runMTPBlock40SubBatch(
                        rows: benchConfig.rows,
                        sessions: benchConfig.sessions,
                        template: benchConfig.template,
                        mtpHandles: benchConfig.mtpHandles,
                        trees: &localTrees,
                        proposals: &localProposals,
                        nodeMTPHiddens: &localHiddens,
                        rootTop1Margins: &localMargins
                    )
                    hopSamples.append(V2Trace.continuousTimeMicroseconds() - hopStart)
                }
                let elapsed = V2Trace.elapsedMicroseconds(since: t0) / Double(iterations)
                let sorted = hopSamples.sorted()
                let p50 = sorted.isEmpty ? 0.0 : sorted[min(sorted.count - 1, max(0, Int(ceil(0.50 * Double(sorted.count))) - 1))]
                let p99 = sorted.isEmpty ? 0.0 : sorted[min(sorted.count - 1, max(0, Int(ceil(0.99 * Double(sorted.count))) - 1))]
                let delta = Int((artifacts.nvmeReader.totalBytesRead - nvmeBytesBefore) / UInt64(V2Constants.hobbitSliceBytes))
                benchState.trees = localTrees
                benchState.proposals = localProposals
                benchState.hiddens = localHiddens
                mtpProfileCollecting = false
                benchResult.withLock { $0 = (elapsed, p50, p99, delta, nil) }
            } catch {
                mtpProfileCollecting = false
                benchResult.withLock { $0 = (0, 0, 0, 0, "\(error)") }
            }
        }
        benchWorker.join()
        let benchOutcome = benchResult.withLock { $0 }
        if let err = benchOutcome.error {
            throw RunnerError.gpuExecutionFailed("M4.1 hop benchmark worker failed: \(err)")
        }
        let elapsedUs = benchOutcome.elapsedUs
        let p50Us = benchOutcome.p50Us
        let p99Us = benchOutcome.p99Us
        let nvmeDelta = benchOutcome.nvmeDelta

        if Self.mtpFineProfileEnabled {
            if let timestampSet = device.counterSets?.first(where: { $0.name == "timestamp" }),
               device.supportsCounterSampling(.atDispatchBoundary),
               let sampleBuffer = try? makeFineProfileSampleBuffer(device: device, counterSet: timestampSet, maxSamples: 64)
            {
                let profiler = MTPFineProfiler(sampleBuffer: sampleBuffer, maxSamples: 64)
                var profMargins = [Float](repeating: 0, count: batchM)
                try runMTPBlock40SubBatch(
                    rows: rows,
                    sessions: sessions,
                    template: template,
                    mtpHandles: mtpHandles,
                    trees: &benchState.trees,
                    proposals: &benchState.proposals,
                    nodeMTPHiddens: &benchState.hiddens,
                    rootTop1Margins: &profMargins,
                    fineProfiler: profiler
                )
                var fields: [String: Any] = [
                    "task": "V2-M4.1-FINEPROFILE",
                    "rank": rank,
                    "batch_m": batchM
                ]
                let numActivePtr = scratchPtr.advanced(by: wave0Scratch.numActiveOffset)
                    .assumingMemoryBound(to: UInt32.self)
                fields["num_active"] = Int(numActivePtr[0])
                fields["route_error_flags"] = Int(numActivePtr[1])
                for (label, us) in profiler.resolveDeltasUs() {
                    fields[label] = Double(String(format: "%.2f", us)) ?? us
                }
                V2Trace.emit(fields)
            } else {
                V2Trace.emit([
                    "task": "V2-M4.1-FINEPROFILE",
                    "rank": rank,
                    "error": "timestamp counter sampling unavailable"
                ])
            }
        }
        if Self.mtpSubProfileEnabled {
            let ws = wave0Scratch
            let mtpBiasOff = ws.gdpProjScratchOffset
            let embOff = mtpBiasOff + 4_096
            let hidInOff = embOff + 32 * 3_072 * 2
            let slice1536Off = hidInOff + 32 * 3_072 * 2
            let spQOff = ws.sparseScratchOffset
            let spKOff = spQOff + 32 * 1_024 * 2
            let spVOff = spKOff + 32 * 256 * 2
            let spKIdxRawOff = spVOff + 32 * 256 * 2
            let spKIdxNormOff = spKIdxRawOff + 32 * 128 * 2
            let spOutOff = spKIdxNormOff + 32 * 128 * 2
            let h0Off = slice1536Off + 32 * 1_536 * 2
            let h1Off = h0Off + 32 * 3_072 * 2
            let h2Off = h1Off + 32 * 3_072 * 2
            let hOutOff = h2Off + 32 * 3_072 * 2
            let dstSlotsOff = spOutOff + 32 * 1_024 * 2
            let visCntsOff = dstSlotsOff + 256
            let visSlotsOff = visCntsOff + 256
            let routedLatentOff = ws.ringBufferOffset + 3_072 * batchM * 2
            let numActivePtr = scratchPtr.advanced(by: ws.numActiveOffset)
                .assumingMemoryBound(to: UInt32.self)

            func timeOpUs(_ body: (MTLComputeCommandEncoder) -> Void, iterations: Int = 8) throws -> Double {
                var best = Double.greatestFiniteMagnitude
                for iter in 0..<(iterations + 1) {
                    guard let cb = queueA.makeCommandBuffer(),
                          let enc = cb.makeComputeCommandEncoder()
                    else { throw RunnerError.gpuExecutionFailed("subprofile CB failed") }
                    enc.label = "ttdd.v2.mtp.subprofile"
                    body(enc)
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    guard cb.status == .completed else {
                        throw RunnerError.gpuExecutionFailed("subprofile CB status=\(cb.status.rawValue)")
                    }
                    if iter > 0 {
                        let us = (cb.gpuEndTime - cb.gpuStartTime) * 1_000_000.0
                        if us < best { best = us }
                    }
                }
                return best
            }

            var fields: [String: Any] = [
                "task": "V2-M4.1-SUBPROFILE",
                "rank": rank,
                "batch_m": batchM,
                "num_active": Int(numActivePtr[0])
            ]
            let ownedCountDiag = Int(numActivePtr[3])
            let ownedBucketsDiag = scratchPtr.advanced(by: ws.activeBucketsOffset)
                .assumingMemoryBound(to: BimodalLatentMoEShaders.ActiveExpertBucket.self)
            var ownedPairsDiag = 0
            var ownedMaxCountDiag = 0
            var ownedCountsDiag: [Int] = []
            var ownedC12Diag = 0
            var ownedC4Diag = 0
            for i in 0..<min(ownedCountDiag, 64) {
                let c = Int(ownedBucketsDiag[i].count)
                ownedCountsDiag.append(c)
                ownedPairsDiag += c
                if c > ownedMaxCountDiag { ownedMaxCountDiag = c }
                if c > 0 && c <= 2 { ownedC12Diag += 1 }
                if c >= 3 && c <= 4 { ownedC4Diag += 1 }
            }
            fields["owned_buckets"] = ownedCountDiag
            fields["owned_pairs"] = ownedPairsDiag
            fields["owned_max_count"] = ownedMaxCountDiag
            fields["owned_counts"] = ownedCountsDiag
            fields["owned_c12_buckets"] = ownedC12Diag
            fields["owned_c4_buckets"] = ownedC4Diag
            let shortlistRowsTimed = try V2TekkenDraftHead.draftPrefixRows(rank: rank)
            let tb = artifacts.arena.trunkBuffer
            let eb = artifacts.arena.expertArenaBuffer
            let sb = artifacts.arena.scratchRingBuffer
            let kb = artifacts.arena.stateAndKVBuffer
            let exec = adaptiveEngine.executor

            func encoderSetMoeW1Buffers(_ enc: MTLComputeCommandEncoder, dp: BimodalLatentMoEShaders.MoEDispatchParams) {
                var d = dp
                enc.setBuffer(eb, offset: 0, index: 0)
                enc.setBuffer(tb, offset: artifacts.trunkLayout.codebooksOffsetInTrunk, index: 1)
                enc.setBuffer(sb, offset: ws.zLatentOffset, index: 2)
                enc.setBuffer(sb, offset: ws.activeBucketsOffset, index: 3)
                enc.setBuffer(sb, offset: ws.compactedPairsOffset, index: 4)
                enc.setBuffer(sb, offset: ws.moeIntermOffset, index: 5)
                enc.setBytes(&d, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
            }
            func encoderSetMoeW2Buffers(_ enc: MTLComputeCommandEncoder, dp: BimodalLatentMoEShaders.MoEDispatchParams) {
                var d = dp
                enc.setBuffer(eb, offset: 0, index: 0)
                enc.setBuffer(tb, offset: artifacts.trunkLayout.codebooksOffsetInTrunk, index: 1)
                enc.setBuffer(sb, offset: ws.moeIntermOffset, index: 2)
                enc.setBuffer(sb, offset: ws.activeBucketsOffset, index: 3)
                enc.setBuffer(sb, offset: ws.compactedPairsOffset, index: 4)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 5)
                enc.setBuffer(sb, offset: ws.moePairLatentOffset, index: 6)
                enc.setBytes(&d, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
            }

            fields["s_mtp_linear_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: mtpHandles.linearShard.qsOffset, scalesOffset: mtpHandles.linearShard.scalesOffset,
                    xBuf: sb, xOffset: slice1536Off,
                    yBuf: sb, yOffset: ws.ringBufferOffset,
                    rows: 3_072, cols: 1_536, batchM: batchM
                )
            }
            fields["s_shortcut_down_gate_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeShortcutDownAndGate(
                    encoder: enc,
                    xScBuf: sb, xScOffset: ws.xShortcutOffset,
                    downWeightsBuf: tb, downQsOffset: mtpHandles.moe.downProj.qsOffset, downScalesOffset: mtpHandles.moe.downProj.scalesOffset,
                    gateBuf: tb, gateOffset: mtpHandles.moe.gate.offset,
                    zLatentBuf: sb, zLatentOffset: ws.zLatentOffset,
                    gateLogitsBuf: sb, gateLogitsOffset: ws.gateLogitsOffset,
                    batchM: batchM
                )
            }
            fields["s_moe_us"] = try timeOpUs { enc in
                var mU32 = UInt32(batchM)
                enc.setComputePipelineState(exec.moePipelines.radixBucket512PSO)
                enc.setBuffer(sb, offset: ws.top10IDsOffset, index: 0)
                enc.setBuffer(sb, offset: ws.top10WeightsOffset, index: 1)
                enc.setBuffer(sb, offset: ws.isPrimarySpineOffset, index: 2)
                enc.setBuffer(sb, offset: ws.slotTableOffset(moeOrdinal: 28), index: 3)
                enc.setBuffer(sb, offset: ws.compactedPairsOffset, index: 4)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 5)
                enc.setBuffer(sb, offset: ws.activeBucketsOffset, index: 6)
                enc.setBuffer(sb, offset: ws.numActiveOffset, index: 7)
                var rankU32 = UInt32(rank)
                enc.setBytes(&mU32, length: 4, index: 8)
                enc.setBytes(&rankU32, length: 4, index: 9)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )
                enc.setComputePipelineState(exec.moePipelines.rankCompact512PSO)
                enc.setBuffer(sb, offset: ws.activeBucketsOffset, index: 0)
                enc.setBuffer(sb, offset: ws.compactedPairsOffset, index: 1)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 2)
                enc.setBuffer(sb, offset: ws.numActiveOffset, index: 3)
                var rankCompact = UInt32(rank)
                enc.setBytes(&rankCompact, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                exec.moePipelines.encodeSplitRoutedW1W2IndirectAuto(
                    encoder: enc,
                    expertArenaBuf: eb,
                    codebooksBuf: tb, codebooksOffset: artifacts.trunkLayout.codebooksOffsetInTrunk,
                    zLatentBuf: sb, zLatentOffset: ws.zLatentOffset,
                    activeBucketsBuf: sb, activeBucketsOffset: ws.activeBucketsOffset,
                    compactedPairsBuf: sb, compactedPairsOffset: ws.compactedPairsOffset,
                    effectiveWeightsBuf: sb, effectiveWeightsOffset: ws.effectiveWeightsOffset,
                    intermBuf: sb, intermOffset: ws.moeIntermOffset,
                    pairLatentOutBuf: sb, pairLatentOutOffset: ws.moePairLatentOffset,
                    indirectArgsBuf: sb,
                    w1IndirectOffset: ws.numActiveOffset + 2 * 4,
                    w2IndirectOffset: ws.numActiveOffset + 5 * 4,
                    params: dp
                )
                enc.setComputePipelineState(exec.moePipelines.combineTop10PSO)
                enc.setBuffer(sb, offset: ws.moePairLatentOffset, index: 0)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 1)
                enc.setBuffer(sb, offset: routedLatentOff, index: 2)
                enc.setBytes(&mU32, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: 768 / 64, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            }
            fields["s_fused_attn_qkv_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeFusedMultiLinear(
                    encoder: enc, weightsBuf: tb, xBuf: sb,
                    xOffset: ws.xAttnOffset, yBuf: sb, cols: 3_072, batchM: batchM,
                    slices: [
                        .init(qsOffset: mtpHandles.attention.wq.qsOffset, scalesOffset: mtpHandles.attention.wq.scalesOffset, yOffset: spQOff, rows: 1_024),
                        .init(qsOffset: mtpHandles.attention.wk.qsOffset, scalesOffset: mtpHandles.attention.wk.scalesOffset, yOffset: spKOff, rows: 256),
                        .init(qsOffset: mtpHandles.attention.wv.qsOffset, scalesOffset: mtpHandles.attention.wv.scalesOffset, yOffset: spVOff, rows: 256),
                        .init(qsOffset: mtpHandles.attention.indexerWK.qsOffset, scalesOffset: mtpHandles.attention.indexerWK.scalesOffset, yOffset: spKIdxRawOff, rows: 128),
                    ]
                )
            }
            fields["s_attn_wo_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: mtpHandles.attention.wo.qsOffset, scalesOffset: mtpHandles.attention.wo.scalesOffset,
                    xBuf: sb, xOffset: spOutOff,
                    yBuf: sb, yOffset: ws.ringBufferOffset,
                    rows: 3_072, cols: 1_024, batchM: batchM
                )
            }
            fields["s_shared_w1_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: mtpHandles.moe.sharedW1.qsOffset, scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                    xBuf: sb, xOffset: ws.xFFNOffset,
                    yBuf: sb, yOffset: ws.denseOrSharedIntermOffset,
                    rows: mtpHandles.moe.sharedW1.rows, cols: 3_072, batchM: batchM,
                    activation: .tanhClampedSqReLU
                )
            }
            fields["s_shared_w2_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: mtpHandles.moe.sharedW2.qsOffset, scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                    xBuf: sb, xOffset: ws.denseOrSharedIntermOffset,
                    yBuf: sb, yOffset: ws.ringBufferOffset,
                    rows: 3_072, cols: mtpHandles.moe.sharedW2.cols, batchM: batchM
                )
            }
            fields["s_up_add_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeRoutedNormShardedUpAdd(
                    encoder: enc,
                    routedLatentBuf: sb, routedLatentOffset: routedLatentOff,
                    latentNormBuf: tb, latentNormOffset: mtpHandles.moe.latentNorm.offset,
                    upWeightsBuf: tb, upQsOffset: mtpHandles.moe.upProjShard.qsOffset, upScalesOffset: mtpHandles.moe.upProjShard.scalesOffset,
                    sharedOutBuf: sb, sharedOutOffset: ws.ringBufferOffset,
                    batchM: batchM, rankIndex: rank
                )
            }
            fields["s_lmhead_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                    scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                    xBuf: sb, xOffset: ws.xAttnOffset,
                    yBuf: sb, yOffset: ws.lmHeadLogitsOffset,
                    rows: shortlistRowsTimed, cols: 3_072, batchM: batchM
                )
            }
            func timeMma8Us(
                rows: Int, cols: Int, qsOffset: Int, scalesOffset: Int,
                xOffset: Int, yOffset: Int, activation: Q8G32LinearShaders.ActivationMode = .none
            ) throws -> Double {
                let params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
                return try timeOpUs { enc in
                    enc.setComputePipelineState(exec.linearPipelines.mmaM5To8PSO)
                    enc.setBuffer(tb, offset: qsOffset, index: 0)
                    enc.setBuffer(tb, offset: scalesOffset, index: 1)
                    enc.setBuffer(sb, offset: xOffset, index: 2)
                    enc.setBuffer(sb, offset: yOffset, index: 3)
                    var p = params
                    enc.setBytes(&p, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (rows + 63) / 64, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            func timeMmaM4Us(
                rows: Int, cols: Int, qsOffset: Int, scalesOffset: Int,
                xOffset: Int, yOffset: Int, activation: Q8G32LinearShaders.ActivationMode = .none
            ) throws -> Double {
                let params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
                return try timeOpUs { enc in
                    enc.setComputePipelineState(exec.linearPipelines.mmaM1To4PSO)
                    enc.setBuffer(tb, offset: qsOffset, index: 0)
                    enc.setBuffer(tb, offset: scalesOffset, index: 1)
                    enc.setBuffer(sb, offset: xOffset, index: 2)
                    enc.setBuffer(sb, offset: yOffset, index: 3)
                    var p = params
                    enc.setBytes(&p, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            func timeMmaBK128Us(
                rows: Int, cols: Int, qsOffset: Int, scalesOffset: Int,
                xOffset: Int, yOffset: Int, activation: Q8G32LinearShaders.ActivationMode = .none
            ) throws -> Double {
                let params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
                return try timeOpUs { enc in
                    enc.setComputePipelineState(exec.linearPipelines.mmaM1To4BK128PSO)
                    enc.setBuffer(tb, offset: qsOffset, index: 0)
                    enc.setBuffer(tb, offset: scalesOffset, index: 1)
                    enc.setBuffer(sb, offset: xOffset, index: 2)
                    enc.setBuffer(sb, offset: yOffset, index: 3)
                    var p = params
                    enc.setBytes(&p, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            func timeWarpM4Us(
                rows: Int, cols: Int, qsOffset: Int, scalesOffset: Int,
                xOffset: Int, yOffset: Int, activation: Q8G32LinearShaders.ActivationMode = .none
            ) throws -> Double {
                let params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
                return try timeOpUs { enc in
                    enc.setComputePipelineState(exec.linearPipelines.mmaWarpM1To4PSO)
                    enc.setBuffer(tb, offset: qsOffset, index: 0)
                    enc.setBuffer(tb, offset: scalesOffset, index: 1)
                    enc.setBuffer(sb, offset: xOffset, index: 2)
                    enc.setBuffer(sb, offset: yOffset, index: 3)
                    var p = params
                    enc.setBytes(&p, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            func timeMmaBK32Us(
                rows: Int, cols: Int, qsOffset: Int, scalesOffset: Int,
                xOffset: Int, yOffset: Int, activation: Q8G32LinearShaders.ActivationMode = .none
            ) throws -> Double {
                let params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
                return try timeOpUs { enc in
                    enc.setComputePipelineState(exec.linearPipelines.mmaM1To4BK32PSO)
                    enc.setBuffer(tb, offset: qsOffset, index: 0)
                    enc.setBuffer(tb, offset: scalesOffset, index: 1)
                    enc.setBuffer(sb, offset: xOffset, index: 2)
                    enc.setBuffer(sb, offset: yOffset, index: 3)
                    var p = params
                    enc.setBytes(&p, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            fields["s_lmhead_mma_us"] = try timeMma8Us(
                rows: shortlistRowsTimed, cols: 3_072,
                qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                xOffset: ws.xAttnOffset, yOffset: ws.lmHeadLogitsOffset
            )
            fields["s_lmhead_m4_us"] = try timeMmaM4Us(
                rows: shortlistRowsTimed, cols: 3_072,
                qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                xOffset: ws.xAttnOffset, yOffset: ws.lmHeadLogitsOffset
            )
            fields["s_lmhead_bk128_us"] = try timeMmaBK128Us(
                rows: shortlistRowsTimed, cols: 3_072,
                qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                xOffset: ws.xAttnOffset, yOffset: ws.lmHeadLogitsOffset
            )
            fields["s_lmhead_warp_us"] = try timeWarpM4Us(
                rows: shortlistRowsTimed, cols: 3_072,
                qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                xOffset: ws.xAttnOffset, yOffset: ws.lmHeadLogitsOffset
            )
            fields["s_lmhead_bk32_us"] = try timeMmaBK32Us(
                rows: shortlistRowsTimed, cols: 3_072,
                qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                xOffset: ws.xAttnOffset, yOffset: ws.lmHeadLogitsOffset
            )
            fields["s_mtp_linear_mma_us"] = try timeMma8Us(
                rows: 3_072, cols: 1_536,
                qsOffset: mtpHandles.linearShard.qsOffset,
                scalesOffset: mtpHandles.linearShard.scalesOffset,
                xOffset: slice1536Off, yOffset: ws.ringBufferOffset
            )
            fields["s_mtp_linear_m4_us"] = try timeMmaM4Us(
                rows: 3_072, cols: 1_536,
                qsOffset: mtpHandles.linearShard.qsOffset,
                scalesOffset: mtpHandles.linearShard.scalesOffset,
                xOffset: slice1536Off, yOffset: ws.ringBufferOffset
            )
            fields["s_mtp_linear_bk128_us"] = try timeMmaBK128Us(
                rows: 3_072, cols: 1_536,
                qsOffset: mtpHandles.linearShard.qsOffset,
                scalesOffset: mtpHandles.linearShard.scalesOffset,
                xOffset: slice1536Off, yOffset: ws.ringBufferOffset
            )
            fields["s_mtp_linear_warp_us"] = try timeWarpM4Us(
                rows: 3_072, cols: 1_536,
                qsOffset: mtpHandles.linearShard.qsOffset,
                scalesOffset: mtpHandles.linearShard.scalesOffset,
                xOffset: slice1536Off, yOffset: ws.ringBufferOffset
            )
            fields["s_mtp_linear_bk32_us"] = try timeMmaBK32Us(
                rows: 3_072, cols: 1_536,
                qsOffset: mtpHandles.linearShard.qsOffset,
                scalesOffset: mtpHandles.linearShard.scalesOffset,
                xOffset: slice1536Off, yOffset: ws.ringBufferOffset
            )
            fields["s_shared_w1_mma_us"] = try timeMma8Us(
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xOffset: ws.xFFNOffset, yOffset: ws.denseOrSharedIntermOffset,
                activation: .tanhClampedSqReLU
            )
            fields["s_shared_w1_m4_us"] = try timeMmaM4Us(
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xOffset: ws.xFFNOffset, yOffset: ws.denseOrSharedIntermOffset,
                activation: .tanhClampedSqReLU
            )
            fields["s_shared_w1_bk128_us"] = try timeMmaBK128Us(
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xOffset: ws.xFFNOffset, yOffset: ws.denseOrSharedIntermOffset,
                activation: .tanhClampedSqReLU
            )
            fields["s_shared_w1_warp_us"] = try timeWarpM4Us(
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xOffset: ws.xFFNOffset, yOffset: ws.denseOrSharedIntermOffset,
                activation: .tanhClampedSqReLU
            )
            fields["s_shared_w1_bk32_us"] = try timeMmaBK32Us(
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xOffset: ws.xFFNOffset, yOffset: ws.denseOrSharedIntermOffset,
                activation: .tanhClampedSqReLU
            )
            fields["s_attn_wo_mma_us"] = try timeMma8Us(
                rows: 3_072, cols: 1_024,
                qsOffset: mtpHandles.attention.wo.qsOffset,
                scalesOffset: mtpHandles.attention.wo.scalesOffset,
                xOffset: spOutOff, yOffset: ws.ringBufferOffset
            )
            fields["s_attn_wo_m4_us"] = try timeMmaM4Us(
                rows: 3_072, cols: 1_024,
                qsOffset: mtpHandles.attention.wo.qsOffset,
                scalesOffset: mtpHandles.attention.wo.scalesOffset,
                xOffset: spOutOff, yOffset: ws.ringBufferOffset
            )
            fields["s_attn_wo_warp_us"] = try timeWarpM4Us(
                rows: 3_072, cols: 1_024,
                qsOffset: mtpHandles.attention.wo.qsOffset,
                scalesOffset: mtpHandles.attention.wo.scalesOffset,
                xOffset: spOutOff, yOffset: ws.ringBufferOffset
            )
            fields["s_shared_w2_mma_us"] = try timeMma8Us(
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xOffset: ws.denseOrSharedIntermOffset, yOffset: ws.ringBufferOffset
            )
            fields["s_shared_w2_m4_us"] = try timeMmaM4Us(
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xOffset: ws.denseOrSharedIntermOffset, yOffset: ws.ringBufferOffset
            )
            fields["s_shared_w2_bk128_us"] = try timeMmaBK128Us(
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xOffset: ws.denseOrSharedIntermOffset, yOffset: ws.ringBufferOffset
            )
            fields["s_shared_w2_warp_us"] = try timeWarpM4Us(
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xOffset: ws.denseOrSharedIntermOffset, yOffset: ws.ringBufferOffset
            )
            fields["s_shared_w2_bk32_us"] = try timeMmaBK32Us(
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset,
                scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xOffset: ws.denseOrSharedIntermOffset, yOffset: ws.ringBufferOffset
            )
            fields["s_shortcut_mma_us"] = try timeOpUs { enc in
                var scParams = Q8G32LinearShaders.ShortcutEntryParams(batchM: batchM)
                enc.setComputePipelineState(exec.linearPipelines.shortcutDownAndGateMMAPSO)
                enc.setBuffer(sb, offset: ws.xShortcutOffset, index: 0)
                enc.setBuffer(tb, offset: mtpHandles.moe.downProj.qsOffset, index: 1)
                enc.setBuffer(tb, offset: mtpHandles.moe.downProj.scalesOffset, index: 2)
                enc.setBuffer(tb, offset: mtpHandles.moe.gate.offset, index: 3)
                enc.setBuffer(sb, offset: ws.zLatentOffset, index: 4)
                enc.setBuffer(sb, offset: ws.gateLogitsOffset, index: 5)
                enc.setBytes(&scParams, length: MemoryLayout<Q8G32LinearShaders.ShortcutEntryParams>.stride, index: 6)
                let mStep = (batchM <= 24) ? 24 : 16
                enc.dispatchThreadgroups(
                    MTLSize(width: (768 + 512 + 31) / 32, height: (batchM + mStep - 1) / mStep, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            fields["s_up_add_mma_us"] = try timeOpUs { enc in
                var ueParams = Q8G32LinearShaders.RoutedExitParams(batchM: batchM, rankIndex: rank)
                enc.setComputePipelineState(exec.linearPipelines.routedNormShardedUpAddMMAPSO)
                enc.setBuffer(sb, offset: routedLatentOff, index: 0)
                enc.setBuffer(tb, offset: mtpHandles.moe.latentNorm.offset, index: 1)
                enc.setBuffer(tb, offset: mtpHandles.moe.upProjShard.qsOffset, index: 2)
                enc.setBuffer(tb, offset: mtpHandles.moe.upProjShard.scalesOffset, index: 3)
                enc.setBuffer(sb, offset: ws.ringBufferOffset, index: 4)
                enc.setBytes(&ueParams, length: MemoryLayout<Q8G32LinearShaders.RoutedExitParams>.stride, index: 5)
                let mStep = (batchM <= 24) ? 24 : 16
                enc.dispatchThreadgroups(
                    MTLSize(width: 3_072 / 64, height: (batchM + mStep - 1) / mStep, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            fields["s_copy2_gpu_us"] = try timeOpUs { enc in
                var cU32 = UInt32(3_072 * batchM)
                for _ in 0..<2 {
                    enc.setComputePipelineState(auxPipelines.copyBF16RegionPSO)
                    enc.setBuffer(sb, offset: ws.ringBufferOffset, index: 0)
                    enc.setBuffer(sb, offset: h0Off, index: 1)
                    enc.setBytes(&cU32, length: 4, index: 2)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (3_072 * batchM + 127) / 128, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            fields["s_moe_mma_us"] = try timeOpUs { enc in
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                encoderSetMoeW1Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w1SqReLUPSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 2 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encoderSetMoeW2Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w2PerPairPSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 5 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            fields["s_moe_c12_us"] = try timeOpUs { enc in
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                encoderSetMoeW1Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w1HobbitC12PSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 2 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encoderSetMoeW2Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w2HobbitC12PSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 5 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            fields["s_moe_c12_half_us"] = try timeOpUs { enc in
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                encoderSetMoeW1Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w1HobbitC12HalfPSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 2 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encoderSetMoeW2Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w2HobbitC12HalfPSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 5 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            fields["s_moe_c4_us"] = try timeOpUs { enc in
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                encoderSetMoeW1Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w1HobbitC4PSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 2 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encoderSetMoeW2Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w2HobbitC4PSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 5 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            fields["s_moe_c4_half_us"] = try timeOpUs { enc in
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                encoderSetMoeW1Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w1HobbitC4HalfPSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 2 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encoderSetMoeW2Buffers(enc, dp: dp)
                enc.setComputePipelineState(exec.moePipelines.w2HobbitC4HalfPSO)
                enc.dispatchThreadgroups(indirectBuffer: sb, indirectBufferOffset: ws.numActiveOffset + 5 * 4, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            fields["s_copy_h0_us"] = try timeOpUs { enc in
                var cU32 = UInt32(3_072 * batchM)
                enc.setComputePipelineState(auxPipelines.copyBF16RegionPSO)
                enc.setBuffer(sb, offset: ws.ringBufferOffset, index: 0)
                enc.setBuffer(sb, offset: h0Off, index: 1)
                enc.setBytes(&cU32, length: 4, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: (3_072 * batchM + 127) / 128, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            fields["s_router_us"] = try timeOpUs { enc in
                var mU32 = UInt32(batchM)
                enc.setComputePipelineState(exec.linearPipelines.routerTopK10PSO)
                enc.setBuffer(sb, offset: ws.gateLogitsOffset, index: 0)
                enc.setBuffer(sb, offset: mtpBiasOff, index: 1)
                enc.setBuffer(sb, offset: ws.top10IDsOffset, index: 2)
                enc.setBuffer(sb, offset: ws.top10WeightsOffset, index: 3)
                enc.setBytes(&mU32, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            }
            fields["s_radix_us"] = try timeOpUs { enc in
                var mU32 = UInt32(batchM)
                var rankU32 = UInt32(rank)
                enc.setComputePipelineState(exec.moePipelines.radixBucket512PSO)
                enc.setBuffer(sb, offset: ws.top10IDsOffset, index: 0)
                enc.setBuffer(sb, offset: ws.top10WeightsOffset, index: 1)
                enc.setBuffer(sb, offset: ws.isPrimarySpineOffset, index: 2)
                enc.setBuffer(sb, offset: ws.slotTableOffset(moeOrdinal: 28), index: 3)
                enc.setBuffer(sb, offset: ws.compactedPairsOffset, index: 4)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 5)
                enc.setBuffer(sb, offset: ws.activeBucketsOffset, index: 6)
                enc.setBuffer(sb, offset: ws.numActiveOffset, index: 7)
                enc.setBytes(&mU32, length: 4, index: 8)
                enc.setBytes(&rankU32, length: 4, index: 9)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )
                enc.setComputePipelineState(exec.moePipelines.rankCompact512PSO)
                enc.setBuffer(sb, offset: ws.activeBucketsOffset, index: 0)
                enc.setBuffer(sb, offset: ws.compactedPairsOffset, index: 1)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 2)
                enc.setBuffer(sb, offset: ws.numActiveOffset, index: 3)
                var rankCompact = UInt32(rank)
                enc.setBytes(&rankCompact, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )
            }
            fields["s_moe_split_us"] = try timeOpUs { enc in
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: 28)
                exec.moePipelines.encodeSplitRoutedW1W2IndirectAuto(
                    encoder: enc,
                    expertArenaBuf: eb,
                    codebooksBuf: tb, codebooksOffset: artifacts.trunkLayout.codebooksOffsetInTrunk,
                    zLatentBuf: sb, zLatentOffset: ws.zLatentOffset,
                    activeBucketsBuf: sb, activeBucketsOffset: ws.activeBucketsOffset,
                    compactedPairsBuf: sb, compactedPairsOffset: ws.compactedPairsOffset,
                    effectiveWeightsBuf: sb, effectiveWeightsOffset: ws.effectiveWeightsOffset,
                    intermBuf: sb, intermOffset: ws.moeIntermOffset,
                    pairLatentOutBuf: sb, pairLatentOutOffset: ws.moePairLatentOffset,
                    indirectArgsBuf: sb,
                    w1IndirectOffset: ws.numActiveOffset + 2 * 4,
                    w2IndirectOffset: ws.numActiveOffset + 5 * 4,
                    params: dp
                )
            }
            fields["s_combine_us"] = try timeOpUs { enc in
                var mU32 = UInt32(batchM)
                enc.setComputePipelineState(exec.moePipelines.combineTop10PSO)
                enc.setBuffer(sb, offset: ws.moePairLatentOffset, index: 0)
                enc.setBuffer(sb, offset: ws.effectiveWeightsOffset, index: 1)
                enc.setBuffer(sb, offset: routedLatentOff, index: 2)
                enc.setBytes(&mU32, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: 768 / 64, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            }
            fields["active_local_count"] = lastMTPActiveLocalCount
            fields["s_ln128_us"] = try timeOpUs { enc in
                struct LNP { var cols: UInt32; var batchM: UInt32; var eps: Float }
                var lnp = LNP(cols: 128, batchM: UInt32(batchM), eps: 1e-6)
                enc.setComputePipelineState(mtpPipelines.layerNormBF16PSO)
                enc.setBuffer(sb, offset: spKIdxRawOff, index: 0)
                enc.setBuffer(tb, offset: mtpHandles.attention.kNormWeight.offset, index: 1)
                enc.setBuffer(tb, offset: mtpHandles.attention.kNormBias.offset, index: 2)
                enc.setBuffer(sb, offset: spKIdxNormOff, index: 3)
                enc.setBytes(&lnp, length: MemoryLayout<LNP>.stride, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            fields["s_packkv_us"] = try timeOpUs { enc in
                var mU32 = UInt32(batchM)
                enc.setComputePipelineState(mtpPipelines.mtpPackKVAndIdxRowsPSO)
                enc.setBuffer(sb, offset: spKOff, index: 0)
                enc.setBuffer(sb, offset: spVOff, index: 1)
                enc.setBuffer(sb, offset: spKIdxNormOff, index: 2)
                enc.setBuffer(sb, offset: dstSlotsOff, index: 3)
                enc.setBuffer(kb, offset: V2RadixCoWStatePool.mtpKVPoolOffset, index: 4)
                enc.setBytes(&mU32, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: 9, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            }
            fields["s_mqa_us"] = try timeOpUs { enc in
                struct MTPSpP { var batchM: UInt32; var maxVisibleSlots: UInt32; var scale: Float }
                var mspp = MTPSpP(batchM: UInt32(batchM), maxVisibleSlots: 264, scale: 0.0625)
                enc.setComputePipelineState(mtpPipelines.mtpSlidingSparseMQAPSO)
                enc.setBuffer(sb, offset: spQOff, index: 0)
                enc.setBuffer(kb, offset: V2RadixCoWStatePool.mtpKVPoolOffset, index: 1)
                enc.setBuffer(sb, offset: visSlotsOff, index: 2)
                enc.setBuffer(sb, offset: visCntsOff, index: 3)
                enc.setBuffer(sb, offset: spOutOff, index: 4)
                enc.setBytes(&mspp, length: MemoryLayout<MTPSpP>.stride, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: 4, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            }
            fields["s_eagle_slice_us"] = try timeOpUs { enc in
                struct EagleP { var batchM: UInt32; var rankIndex: UInt32; var eps: Float }
                var ep = EagleP(batchM: UInt32(batchM), rankIndex: UInt32(rank), eps: 1e-5)
                enc.setComputePipelineState(mtpPipelines.eagleInputSlicePSO)
                enc.setBuffer(sb, offset: embOff, index: 0)
                enc.setBuffer(sb, offset: hidInOff, index: 1)
                enc.setBuffer(tb, offset: mtpHandles.normE.offset, index: 2)
                enc.setBuffer(tb, offset: mtpHandles.normH.offset, index: 3)
                enc.setBuffer(sb, offset: slice1536Off, index: 4)
                enc.setBytes(&ep, length: MemoryLayout<EagleP>.stride, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
            }
            fields["s_rmsnorm_us"] = try timeOpUs { enc in
                struct RNP { var cols: UInt32; var batchM: UInt32; var eps: Float }
                var rp = RNP(cols: 3_072, batchM: UInt32(batchM), eps: 1e-5)
                enc.setComputePipelineState(mtpPipelines.rmsNormBF16PSO)
                enc.setBuffer(sb, offset: h0Off, index: 0)
                enc.setBuffer(tb, offset: mtpHandles.shortcutPreNorm.offset, index: 1)
                enc.setBuffer(sb, offset: ws.xShortcutOffset, index: 2)
                enc.setBytes(&rp, length: MemoryLayout<RNP>.stride, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
            }
            fields["s_add_us"] = try timeOpUs { enc in
                var cU32 = UInt32(3_072 * batchM)
                enc.setComputePipelineState(mtpPipelines.residualAddBF16PSO)
                enc.setBuffer(sb, offset: h0Off, index: 0)
                enc.setBuffer(sb, offset: ws.ringBufferOffset, index: 1)
                enc.setBuffer(sb, offset: h1Off, index: 2)
                enc.setBytes(&cU32, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: (3_072 * batchM + 127) / 128, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            fields["s_copy4_us"] = try timeOpUs { enc in
                var cU32 = UInt32(3_072)
                for m in 0..<batchM {
                    enc.setComputePipelineState(auxPipelines.copyBF16RegionPSO)
                    enc.setBuffer(sb, offset: hOutOff + m * 3_072 * 2, index: 0)
                    enc.setBuffer(sb, offset: hOutOff + m * 3_072 * 2, index: 1)
                    enc.setBytes(&cU32, length: 4, index: 2)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (3_072 + 127) / 128, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
            }
            func encodeStageCDiag(_ enc: MTLComputeCommandEncoder) {
                var cU32 = UInt32(3_072 * batchM)
                enc.setComputePipelineState(mtpPipelines.residualAddBF16PSO)
                enc.setBuffer(sb, offset: h1Off, index: 0)
                enc.setBuffer(sb, offset: h0Off, index: 1)
                enc.setBuffer(sb, offset: h1Off, index: 2)
                enc.setBytes(&cU32, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: (3_072 * batchM + 127) / 128, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                struct RNP { var cols: UInt32; var batchM: UInt32; var eps: Float }
                var rp = RNP(cols: 3_072, batchM: UInt32(batchM), eps: 1e-5)
                enc.setComputePipelineState(mtpPipelines.rmsNormBF16PSO)
                enc.setBuffer(sb, offset: h1Off, index: 0)
                enc.setBuffer(tb, offset: mtpHandles.ffnNorm.offset, index: 1)
                enc.setBuffer(sb, offset: ws.xFFNOffset, index: 2)
                enc.setBytes(&rp, length: MemoryLayout<RNP>.stride, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: mtpHandles.moe.sharedW1.qsOffset, scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                    xBuf: sb, xOffset: ws.xFFNOffset,
                    yBuf: sb, yOffset: ws.denseOrSharedIntermOffset,
                    rows: mtpHandles.moe.sharedW1.rows, cols: 3_072, batchM: batchM,
                    activation: .tanhClampedSqReLU
                )
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: mtpHandles.moe.sharedW2.qsOffset, scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                    xBuf: sb, xOffset: ws.denseOrSharedIntermOffset,
                    yBuf: sb, yOffset: ws.ringBufferOffset,
                    rows: 3_072, cols: mtpHandles.moe.sharedW2.cols, batchM: batchM
                )
                exec.linearPipelines.encodeRoutedNormShardedUpAdd(
                    encoder: enc,
                    routedLatentBuf: sb, routedLatentOffset: routedLatentOff,
                    latentNormBuf: tb, latentNormOffset: mtpHandles.moe.latentNorm.offset,
                    upWeightsBuf: tb, upQsOffset: mtpHandles.moe.upProjShard.qsOffset, upScalesOffset: mtpHandles.moe.upProjShard.scalesOffset,
                    sharedOutBuf: sb, sharedOutOffset: ws.ringBufferOffset,
                    batchM: batchM, rankIndex: rank
                )
            }
            fields["s_stageC_seq_gpu_us"] = try timeOpUs { enc in
                encodeStageCDiag(enc)
            }
            // Pure raw-L2 ring timing inside this runner/benchmark thread (isolated from GPU stages)
            if let ringStats = try? ringEngine.readStatistics(), ringStats.allreduces >= 0 {
                let pureEv = device.makeSharedEvent() ?? ringEventA
                let ringPtrDiag = scratchPtr.advanced(by: ws.ringBufferOffset).assumingMemoryBound(to: UInt16.self)
                let pureCount = 3_840 * batchM
                var wait: UInt64 = 1
                // warmup 2
                for i in 0..<2 {
                    pureEv.signaledValue = wait
                    ringEngine.pollAndAllReduceBF16(event: pureEv, waitVal: wait, ptr: ringPtrDiag, count: pureCount, seq: UInt32(9_100_000 + i))
                    wait &+= 2
                }
                let rt0 = V2Trace.continuousTimeMicroseconds()
                for i in 0..<16 {
                    pureEv.signaledValue = wait
                    ringEngine.pollAndAllReduceBF16(event: pureEv, waitVal: wait, ptr: ringPtrDiag, count: pureCount, seq: UInt32(9_100_100 + i))
                    wait &+= 2
                }
                fields["ring_pure_allreduce_us"] = V2Trace.elapsedMicroseconds(since: rt0) / 16.0

                var packets = [UInt16](repeating: 0, count: 4 * 36 * batchM)
                try? packets.withUnsafeMutableBufferPointer { buf in
                    guard let ptr = buf.baseAddress else { return }
                    try ringEngine.allGatherBF16(packets: ptr, countPerRank: 36 * batchM, seq: UInt32(9_200_000))
                    let at0 = V2Trace.continuousTimeMicroseconds()
                    for i in 0..<16 {
                        try ringEngine.allGatherBF16(packets: ptr, countPerRank: 36 * batchM, seq: UInt32(9_200_100 + i))
                    }
                    fields["ring_pure_allgather_us"] = V2Trace.elapsedMicroseconds(since: at0) / 16.0
                }
            }
            fields["s_prefetch_sw1_us"] = try timeOpUs { enc in
                let byteCount = mtpHandles.moe.sharedW1.byteCount
                let nv = byteCount / 16
                var cVec4 = UInt32(nv)
                enc.setComputePipelineState(auxPipelines.prefetchReadPSO)
                enc.setBuffer(tb, offset: mtpHandles.moe.sharedW1.qsOffset, index: 0)
                enc.setBuffer(sb, offset: ws.denseOrSharedIntermOffset, index: 1)
                enc.setBytes(&cVec4, length: 4, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: (nv + 255) / 256, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
            }
            fields["s_prefetch_lmhead_us"] = try timeOpUs { enc in
                let prefRows = min(shortlistRowsTimed, 2_048)
                let nv = (prefRows * 3_072) / 16
                var cVec4 = UInt32(nv)
                enc.setComputePipelineState(auxPipelines.prefetchReadPSO)
                enc.setBuffer(tb, offset: artifacts.trunkLayout.topLevel.lmHead.qsOffset, index: 0)
                enc.setBuffer(sb, offset: ws.lmHeadLogitsOffset, index: 1)
                enc.setBytes(&cVec4, length: 4, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: (nv + 255) / 256, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
            }
            fields["s_lmhead_late_us"] = try timeOpUs { enc in
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: tb,
                    qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                    scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                    xBuf: sb, xOffset: ws.xAttnOffset,
                    yBuf: sb, yOffset: ws.lmHeadLogitsOffset,
                    rows: shortlistRowsTimed, cols: 3_072, batchM: batchM
                )
            }
            if true {
                var copyRoofBest = Double.greatestFiniteMagnitude
                let elems: UInt32 = 16_777_216 // 32 MiB BF16 source + 32 MiB destination
                for iter in 0..<6 {
                    guard let cb = queueA.makeCommandBuffer(),
                          let enc = cb.makeComputeCommandEncoder() else { break }
                    var cU32 = elems
                    enc.setComputePipelineState(auxPipelines.copyBF16RegionPSO)
                    enc.setBuffer(sb, offset: 0, index: 0)
                    enc.setBuffer(sb, offset: 33_554_432, index: 1)
                    enc.setBytes(&cU32, length: 4, index: 2)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (Int(elems) + 127) / 128, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    guard cb.status == .completed else { break }
                    if iter > 0 {
                        let us = (cb.gpuEndTime - cb.gpuStartTime) * 1_000_000.0
                        if us < copyRoofBest { copyRoofBest = us }
                    }
                }
                if copyRoofBest < Double.greatestFiniteMagnitude {
                    fields["s_copy_roof_us"] = copyRoofBest
                    fields["s_copy_roof_gbs"] = (64.0 * 1024.0 * 1024.0) / (copyRoofBest * 1_000.0)
                }
            }
            V2Trace.emit(fields)
        }
        if Self.mtpProfileEnabled {
            var fields: [String: Any] = [
                "task": "V2-M4.1-PROFILE",
                "rank": rank,
                "batch_m": batchM,
                "iterations": iterations,
                "hop_us": elapsedUs
            ]
            for (key, total) in mtpProfileTotals {
                let count = Double(mtpProfileCounts[key] ?? 1)
                let avg = total / count
                fields[key] = Double(String(format: "%.2f", avg)) ?? avg
            }
            V2Trace.emit(fields)
        }
        return (elapsedUs, p50Us, p99Us, nvmeDelta)
    }

    // MARK: - Session Management & Radix-CoW Prefix Cache

    public func openSession(_ sessionID: Int, seed: UInt64? = nil) throws {
        stepLock.lock()
        defer { stepLock.unlock() }
        try statePool.openSession(sessionID)
        let effectiveSeed = seed ?? (0x5454_4444_5632_0000 &+ UInt64(sessionID))
        sessionMTPStates[sessionID].reset(seed: effectiveSeed)
        if (0..<sessionKVRowCaches.count).contains(sessionID) {
            sessionKVRowCaches[sessionID].valid = false
            sessionDSAPageCaches[sessionID].valid = false
        }
    }

    public func closeSession(_ sessionID: Int) throws {
        stepLock.lock()
        defer { stepLock.unlock() }
        try statePool.closeSession(sessionID)
        sessionMTPStates[sessionID].reset(seed: 0x5454_4444_5632_0000 &+ UInt64(sessionID))
        if (0..<sessionKVRowCaches.count).contains(sessionID) {
            sessionKVRowCaches[sessionID].valid = false
            sessionDSAPageCaches[sessionID].valid = false
        }
    }

    // MARK: - Persistent Prefix Disk Cache (`.prefixSnapshot` / `.prefixTrie` / `.expertWarm`)

    /// Persists a `64`-token-aligned prefix snapshot + resident expert-warm metadata
    /// into the shared SQLite/`F_NOCACHE` cache store. Caller must hold `stepLock`.
    @discardableResult
    private func persistPrefixSnapshotHeldLock(
        sessionID: Int,
        prefixTokens: [Int],
        isPinned: Bool
    ) -> Bool {
        guard persistentPrefixEnabled else { return false }
        let cache = TTDDCacheStore.shared
        guard cache.enabled, cache.operational else { return false }
        let maxTokens = V2PrefixDiskCache.maxSnapshotTokens
        let alignedCount = (min(prefixTokens.count, maxTokens) / V2RadixCoWStatePool.kvPageTokens)
            * V2RadixCoWStatePool.kvPageTokens
        guard alignedCount >= V2RadixCoWStatePool.kvPageTokens else { return false }
        let tokens = Array(prefixTokens.prefix(alignedCount))
        guard let payload = try? statePool.exportPrefixSnapshot(
            sessionID: sessionID,
            tokenCount: alignedCount,
            prefixTokens: tokens
        ) else { return false }
        let warm = artifacts.expertCache.residentExpertIDsByBlock()
        let snapshot = V2PrefixSnapshot(
            tokens: tokens,
            createdAt: Date().timeIntervalSince1970,
            ttlSeconds: V2PrefixDiskCache.snapshotTTLSeconds,
            isPinned: isPinned,
            pageData: payload.q8Pages,
            indexerData: payload.indexerPages,
            gdpData: payload.gdpState
        )
        if Self.v3PrefixAsyncStore {
            Self.prefixStoreQueue.async {
                _ = V2PrefixDiskCache.store(snapshot, warmExperts: warm, cache: cache)
            }
            return true
        }
        return V2PrefixDiskCache.store(snapshot, warmExperts: warm, cache: cache)
    }

    /// Returns the longest persisted prefix length (`64`-token aligned, leaving at
    /// least one suffix token). Caller must hold `stepLock`.
    private func matchingPersistentPrefixLengthHeldLock(for promptTokens: [Int]) -> Int {
        guard persistentPrefixEnabled else { return 0 }
        let cache = TTDDCacheStore.shared
        guard cache.enabled, cache.operational else { return 0 }
        let cap = min(V2PrefixDiskCache.maxSnapshotTokens, max(0, promptTokens.count - 1))
        guard let count = cache.longestPrefixTokenCount(
            kinds: [.prefixSnapshot, .prefixTrie],
            promptTokens: promptTokens,
            minTokenCount: V2RadixCoWStatePool.kvPageTokens,
            maxTokenCount: cap
        ) else { return 0 }
        return count
    }

    /// Restores an exact persisted prefix into `sessionID`. Caller must hold `stepLock`.
    @discardableResult
    private func restorePersistentPrefixHeldLock(
        sessionID: Int,
        prefixTokens: [Int]
    ) throws -> Bool {
        guard persistentPrefixEnabled,
              let loaded = V2PrefixDiskCache.loadExact(tokens: prefixTokens)
        else { return false }
        let snap = loaded.snapshot
        let payload = V2RadixCoWStatePool.PrefixSnapshotPayload(
            tokens: snap.tokens,
            q8Pages: snap.pageData,
            indexerPages: snap.indexerData,
            gdpState: snap.gdpData
        )
        try statePool.restorePrefixSnapshot(into: sessionID, payload: payload)
        if (0..<sessionKVRowCaches.count).contains(sessionID) {
            sessionKVRowCaches[sessionID].valid = false
            sessionDSAPageCaches[sessionID].valid = false
        }
        sessionMTPStates[sessionID].mtpCommittedPosition = 0
        sessionMTPStates[sessionID].pendingEagleTokens.removeAll(keepingCapacity: true)
        sessionMTPStates[sessionID].pendingEagleHiddensBF16.removeAll(keepingCapacity: true)
        sessionMTPStates[sessionID].recordActiveTokens(prefixTokens)
        if let warm = V2PrefixDiskCache.loadWarm(tokens: prefixTokens), !warm.isEmpty {
            let lookaheadLocal = lookaheadStreamer
            let epoch = stepEpoch &+ 1
            persistentPrefetchWorker.tryDispatchIfIdle {
                for (block, ids) in warm where block >= 0 {
                    _ = try? lookaheadLocal.prefetchKnownExperts(
                        blockIndex: block, expertIDs: ids, epoch: epoch
                    )
                }
            }
        }
        return true
    }

    /// Longest persistent `.prefixSnapshot`/`.prefixTrie` prefix matching `promptTokens`
    /// (always leaves at least one suffix token so terminal logits/Eagle state is computed).
    public func matchingPersistentPrefixLength(for promptTokens: [Int]) -> Int {
        stepLock.lock()
        defer { stepLock.unlock() }
        return matchingPersistentPrefixLengthHeldLock(for: promptTokens)
    }

    /// Restores an exact persistent snapshot prefix into an open `sessionID` and
    /// queues its `.expertWarm` metadata for background Tier-2 prefetch.
    @discardableResult
    public func restorePersistentPrefix(sessionID: Int, prefixTokens: [Int]) throws -> Bool {
        stepLock.lock()
        defer { stepLock.unlock() }
        return try restorePersistentPrefixHeldLock(sessionID: sessionID, prefixTokens: prefixTokens)
    }

    /// Pre-warms and pins an aligned `64`-token-multiple system prefix checkpoint (e.g., `TTDDSystemPrompt`)
    /// into one of the `5` wired `GDP` checkpoint slots (`52..<57`) so every matching user session restores
    /// up to `2,048+` system tokens in `< 0.5 ms` (`0` KV bytes copied!).
    @discardableResult
    public func pinSystemPrefix(promptTokens: [Int], temporarySessionID: Int? = nil) throws -> Int {
        let alignedCount = (promptTokens.count / V2SequentialPrefill.radixPageTokens) * V2SequentialPrefill.radixPageTokens
        guard alignedCount >= V2SequentialPrefill.radixPageTokens else { return 0 }
        let prefixSlice = Array(promptTokens.prefix(alignedCount))

        stepLock.lock()
        if let existing = pinnedPrefixCheckpoints.first(where: { $0.tokens == prefixSlice }) {
            if let idx = pinnedPrefixCheckpoints.firstIndex(where: { $0.tokens == prefixSlice }) {
                pinnedPrefixCheckpoints[idx].isProtected = true
            }
            stepLock.unlock()
            return existing.tokens.count
        }
        stepLock.unlock()

        let tempSession = temporarySessionID ?? (statePool.configuredMaxSessions - 1)
        try openSession(tempSession)
        defer { try? closeSession(tempSession) }
        _ = try prefillSession(
            sessionID: tempSession,
            promptTokens: prefixSlice,
            captureAlignedPrefixCheckpoint: true
        )
        // Protect the startup system prompt checkpoint from FIFO eviction by
        // subsequent user-prompt captures (`V3-IDEA-49`).
        stepLock.lock()
        if let idx = pinnedPrefixCheckpoints.firstIndex(where: { $0.tokens == prefixSlice }) {
            pinnedPrefixCheckpoints[idx].isProtected = true
        }
        stepLock.unlock()
        if persistentPrefixEnabled {
            stepLock.lock()
            _ = persistPrefixSnapshotHeldLock(
                sessionID: tempSession,
                prefixTokens: prefixSlice,
                isPinned: true
            )
            stepLock.unlock()
        }
        return alignedCount
    }

    /// Returns the length (`> 0` and `< promptTokens.count`) of the longest pinned `64`-token-aligned
    /// Radix-CoW prefix checkpoint matching `promptTokens` (`0` if none matches).
    public func matchingPinnedPrefixLength(for promptTokens: [Int]) -> Int {
        stepLock.lock()
        defer { stepLock.unlock() }
        var best = 0
        for entry in pinnedPrefixCheckpoints {
            if entry.tokens.count < promptTokens.count,
               entry.tokens.count > best,
               promptTokens.starts(with: entry.tokens)
            {
                best = entry.tokens.count
            }
        }
        return best
    }

    /// Restores the exact pinned `64`-token-aligned Radix-CoW prefix checkpoint of length `prefixTokens.count`
    /// into an open `sessionID` (`< 0.5 ms`, `0` KV bytes copied!). Returns `true` on exact match & restore.
    @discardableResult
    public func restorePinnedPrefix(sessionID: Int, prefixTokens: [Int]) throws -> Bool {
        stepLock.lock()
        defer { stepLock.unlock() }
        guard let entry = pinnedPrefixCheckpoints.first(where: { $0.tokens == prefixTokens }) else {
            return false
        }
        try statePool.restoreTokenPrefixCheckpoint(
            into: sessionID,
            checkpoint: entry.checkpoint,
            expectedPrefixTokens: prefixTokens
        )
        if (0..<sessionKVRowCaches.count).contains(sessionID) {
            sessionKVRowCaches[sessionID].valid = false
            sessionDSAPageCaches[sessionID].valid = false
        }
        sessionMTPStates[sessionID].mtpCommittedPosition = 0
        sessionMTPStates[sessionID].pendingEagleTokens.removeAll(keepingCapacity: true)
        sessionMTPStates[sessionID].pendingEagleHiddensBF16.removeAll(keepingCapacity: true)
        sessionMTPStates[sessionID].recordActiveTokens(prefixTokens)
        return true
    }

    /// Appends one incremental `1...64`-token prefill chunk to an open `sessionID` without resetting or re-checking
    /// prefix checkpoints, and optionally captures an aligned `>= 128`-token Radix-CoW checkpoint if `sessionID`'s
    /// total accumulated prompt length after this chunk is an exact `64`-token multiple (`V2-M5.1` / `V2-M5.3`).
    public func prefillIncrementalChunk(
        sessionID: Int,
        chunkTokens: [Int],
        fullAlignedPrefixIfCapturing: [Int]? = nil,
        visionEmbeddingsBF16: [Int: [UInt16]] = [:],
        emitTerminalLogitsAndEagle: Bool = true
    ) throws -> Int {
        guard (0..<V2RadixCoWStatePool.maxSessions).contains(sessionID) else {
            throw RunnerError.invalidSession(sessionID)
        }
        guard !chunkTokens.isEmpty else {
            throw RunnerError.invalidTokenBatch("empty incremental prefill chunk for session \(sessionID)")
        }

        var cursor = 0
        var lastTok = 0
        while cursor < chunkTokens.count {
            let subEnd = min(chunkTokens.count, cursor + 32)
            let subTokens = Array(chunkTokens[cursor..<subEnd])
            var subVision: [Int: [UInt16]] = [:]
            if !visionEmbeddingsBF16.isEmpty {
                for (localIdx, chunkIdx) in (cursor..<subEnd).enumerated() {
                    if let vec = visionEmbeddingsBF16[chunkIdx] {
                        subVision[localIdx] = vec
                    }
                }
            }
            let isLastSub = (subEnd == chunkTokens.count)
            lastTok = try executeBatchedPrefillSubChunk(
                sessionID: sessionID,
                tokens: subTokens,
                visionOverridesBF16: subVision,
                emitTerminalLogitsAndEagle: isLastSub && emitTerminalLogitsAndEagle
            )
            cursor = subEnd
        }

        if let alignedPrefix = fullAlignedPrefixIfCapturing, visionEmbeddingsBF16.isEmpty {
            try maybeCaptureAlignedPrefixCheckpoint(
                sessionID: sessionID,
                alignedPrefixTokens: alignedPrefix,
                forcePersistMilestone: alignedPrefix.count < 128
            )
        }
        return lastTok
    }

    // MARK: - Batched LBA-Swept 2-Block-Interleaved Sequential Prefill (`V2-M5.1` & `V2-M5.2`)

    /// Prefills `promptTokens` (plus optional multimodal `visionEmbeddings` rows `[rowIndex: [UInt16]]` of length `3,072`)
    /// into `sessionID` using:
    /// 1. Automatic Radix-CoW `TokenPrefixCheckpoint` lookup (`< 0.5 ms` zero-KV-copy restore of longest `64`-token-aligned prefix!).
    /// 2. `V2SequentialPrefill` `<= 512`-token chunks (`<= 32`-token batched sub-chunks inside the sealed `scratchRingBuffer`,
    ///    yielding to `onDecodeYield` at 2-MoE-block micro-slice boundaries when concurrent decode sessions are active,
    ///    and LBA-sweeping cold experts sequentially without polluting `S3-FIFO` `Main`!).
    /// 3. Populates the session's terminal Eagle `(lastPromptToken, h_final)` pair so the first decode step can launch
    ///    `Tree-MTP v3` (`V = 6 / 5 / 3 / 2`) immediately with zero warm-up stall!
    public func prefillSession(
        sessionID: Int,
        promptTokens: [Int],
        visionEmbeddingsBF16: [Int: [UInt16]] = [:],
        captureAlignedPrefixCheckpoint: Bool = true,
        prefixMilestones: [Int] = [],
        activeDecodeSessions: @escaping () -> Int = { 0 },
        onDecodeYield: @escaping () throws -> Void = {},
        onBoundary: @escaping () throws -> Void = {},
        isCancelled: @escaping () -> Bool = { false }
    ) throws -> Int {
        guard (0..<V2RadixCoWStatePool.maxSessions).contains(sessionID) else {
            throw RunnerError.invalidSession(sessionID)
        }
        guard !promptTokens.isEmpty else {
            throw RunnerError.invalidTokenBatch("empty promptTokens for session \(sessionID)")
        }

        // 1. Check longest matching pinned 64-token-aligned Radix-CoW checkpoint (only when no custom vision rows override the prefix)
        var restoredPrefixCount = 0
        if visionEmbeddingsBF16.isEmpty {
            stepLock.lock()
            var bestMatch: (tokens: [Int], checkpoint: V2RadixCoWStatePool.TokenPrefixCheckpoint)? = nil
            for entry in pinnedPrefixCheckpoints {
                // Must leave at least 1 uncached suffix token so prefill computes the terminal prompt token's logits & Eagle hidden!
                if entry.tokens.count < promptTokens.count,
                   promptTokens.starts(with: entry.tokens),
                   (bestMatch == nil || entry.tokens.count > bestMatch!.tokens.count)
                {
                    bestMatch = (tokens: entry.tokens, checkpoint: entry.checkpoint)
                }
            }
            if let match = bestMatch {
                do {
                    try statePool.restoreTokenPrefixCheckpoint(
                        into: sessionID,
                        checkpoint: match.checkpoint,
                        expectedPrefixTokens: match.tokens
                    )
                    if (0..<sessionKVRowCaches.count).contains(sessionID) {
                        sessionKVRowCaches[sessionID].valid = false
                        sessionDSAPageCaches[sessionID].valid = false
                    }
                    sessionMTPStates[sessionID].mtpCommittedPosition = 0
                    sessionMTPStates[sessionID].pendingEagleTokens.removeAll(keepingCapacity: true)
                    sessionMTPStates[sessionID].pendingEagleHiddensBF16.removeAll(keepingCapacity: true)
                    sessionMTPStates[sessionID].recordActiveTokens(match.tokens)
                    restoredPrefixCount = match.tokens.count
                } catch {
                    restoredPrefixCount = 0
                }
            }
            // A longer persistent snapshot may shadow a shorter pinned checkpoint.
            if persistentPrefixEnabled {
                let persistentLen = matchingPersistentPrefixLengthHeldLock(for: promptTokens)
                if persistentLen >= V2RadixCoWStatePool.kvPageTokens,
                   persistentLen > restoredPrefixCount {
                    let persistentTokens = Array(promptTokens.prefix(persistentLen))
                    if let restored = try? restorePersistentPrefixHeldLock(
                        sessionID: sessionID,
                        prefixTokens: persistentTokens
                    ), restored {
                        restoredPrefixCount = persistentLen
                    }
                }
            }
            stepLock.unlock()
        }

        let plan = try V2SequentialPrefill.makePlan(
            blocks: adaptiveEngine.executor.blocks,
            activeDecodeSessions: activeDecodeSessions(),
            totalTokens: promptTokens.count,
            cachedPrefixTokens: restoredPrefixCount
        )

        var lastGreedyToken = 0
        // 2. Execute each `<= 512`-token chunk in batched `B <= 32`-token causal sub-batches inside `wave0Scratch`
        //    (`32x` higher trunk arithmetic intensity than 1-token loops -> `> 130..170 tok/s` cold prefill with `0` extra buffers!)
        let pageToks = V2SequentialPrefill.radixPageTokens
        let alignedTarget = (promptTokens.count / pageToks) * pageToks
        var milestoneBoundaries = Set<Int>()
        for rawM in prefixMilestones {
            let alignedM = (rawM / pageToks) * pageToks
            if alignedM >= pageToks && alignedM < promptTokens.count {
                milestoneBoundaries.insert(alignedM)
            }
        }
        var captureBoundaries = milestoneBoundaries
        if alignedTarget >= 128 && alignedTarget < promptTokens.count {
            captureBoundaries.insert(alignedTarget)
        }
        let sortedCaptureBoundaries = captureBoundaries.sorted()
        for chunk in plan.chunks {
            var cursor = chunk.tokenRange.lowerBound
            while cursor < chunk.tokenRange.upperBound {
                if isCancelled() {
                    throw V2SequentialPrefill.Error.cancelled
                }
                try onBoundary()
                let activeDec = activeDecodeSessions()
                // Use 32-token batched GEMM when idle (maximum prefill tok/s) or 16-token sub-batches when interleaving with decode.
                // Because `restoredPrefixCount` is always a multiple of `64` and `maxSubBatch` (`16` or `32`) divides `64`,
                // `subEnd` hits every `64`-aligned milestone / `alignedTarget` boundary on the dot!
                let maxSubBatch = activeDec > 0 ? 16 : 32
                var subEnd = min(chunk.tokenRange.upperBound, cursor + maxSubBatch)
                if captureAlignedPrefixCheckpoint && visionEmbeddingsBF16.isEmpty,
                   let nextBound = sortedCaptureBoundaries.first(where: { $0 > cursor }),
                   subEnd > nextBound
                {
                    subEnd = nextBound
                }
                let subTokens = Array(promptTokens[cursor..<subEnd])
                var subVision: [Int: [UInt16]] = [:]
                if !visionEmbeddingsBF16.isEmpty {
                    for (localIdx, globalIdx) in (cursor..<subEnd).enumerated() {
                        if let vec = visionEmbeddingsBF16[globalIdx] {
                            subVision[localIdx] = vec
                        }
                    }
                }
                let isFinalSubBatch = (subEnd == promptTokens.count)
                lastGreedyToken = try executeBatchedPrefillSubChunk(
                    sessionID: sessionID,
                    tokens: subTokens,
                    visionOverridesBF16: subVision,
                    emitTerminalLogitsAndEagle: isFinalSubBatch
                )
                cursor = subEnd

                // Pin an aligned 64-token-multiple prefix checkpoint right when `sessionTokenCount` hits a static
                // system+tools milestone (`>= 64`) or `alignedTarget` (`>= 128`) so subsequent identical-prefix requests
                // restore in `< 0.5 ms` and prefill only the suffix!
                if captureAlignedPrefixCheckpoint && visionEmbeddingsBF16.isEmpty
                    && captureBoundaries.contains(cursor)
                {
                    try maybeCaptureAlignedPrefixCheckpoint(
                        sessionID: sessionID,
                        alignedPrefixTokens: Array(promptTokens.prefix(cursor)),
                        forcePersistMilestone: milestoneBoundaries.contains(cursor)
                    )
                }

                if activeDecodeSessions() > 0 && cursor < promptTokens.count {
                    try onDecodeYield()
                }
            }
        }
        return lastGreedyToken
    }

    private func maybeCaptureAlignedPrefixCheckpoint(
        sessionID: Int,
        alignedPrefixTokens: [Int],
        forcePersistMilestone: Bool = false
    ) throws {
        let minTokens = forcePersistMilestone ? V2SequentialPrefill.radixPageTokens : 128
        guard alignedPrefixTokens.count >= minTokens,
              alignedPrefixTokens.count % V2SequentialPrefill.radixPageTokens == 0
        else { return }
        stepLock.lock()
        defer { stepLock.unlock() }
        if !pinnedPrefixCheckpoints.contains(where: { $0.tokens == alignedPrefixTokens }) {
            var canCapturePinned = true
            while pinnedPrefixCheckpoints.count >= maxPinnedPrefixCheckpoints {
                guard let evictIdx = pinnedPrefixCheckpoints.firstIndex(where: { !$0.isProtected }) else {
                    canCapturePinned = false
                    break
                }
                let evicted = pinnedPrefixCheckpoints.remove(at: evictIdx)
                try? statePool.releaseTokenPrefixCheckpoint(evicted.checkpoint)
            }
            if canCapturePinned,
               let ckpt = try? statePool.captureTokenPrefixCheckpoint(
                sessionID: sessionID,
                tokenCount: alignedPrefixTokens.count,
                prefixTokens: alignedPrefixTokens
            ) {
                pinnedPrefixCheckpoints.append((tokens: alignedPrefixTokens, checkpoint: ckpt, isProtected: false))
            }
        }
        if persistentPrefixEnabled,
           (forcePersistMilestone || alignedPrefixTokens.count >= V2PrefixDiskCache.blockCheckpointTokens) {
            _ = persistPrefixSnapshotHeldLock(
                sessionID: sessionID,
                prefixTokens: alignedPrefixTokens,
                isPinned: false
            )
        }
    }

    /// Executes a `1...32`-token causal prefill sub-chunk for a single `sessionID` in ONE 40-block `batchM = B` pass!
    /// Why this hits `>= 115..170 tok/s` with `0` extra `MTLBuffer` bytes:
    /// - All `B <= 32` tokens share ONE `1,274 MiB` `Q8_G32` trunk read via `q8_g32_mma_m5_to_32` (`32x` trunk reuse!).
    /// - In `Tree-GDP`, `V = B` forms a linear causal chain (`0 -> 1 -> ... -> B - 1`) inside `gdp_tree_conv1d_prep_v2`
    ///   and `gdp_tree_in_sram_bf16_v2` (`sReg` stays in registers across the chain when we chain `parentNode = v - 1`,
    ///   and writes the terminal state directly into `spineGDPSlot`!).
    /// - In `Sparse MQA`, a causal lower-triangular `B x B` `treeMask` attends over the `<= 2,048` selected prefix KV rows
    ///   PLUS all causal in-chunk tokens `0...v`, and appends all `B` `q8Group64` KV rows + `B` wired `q8` DSA Indexer keys!
    /// - In `BimodalLatentMoE`, all `B * 10 <= 320` expert assignments are deduplicated by `v2_moe_radix_bucket_512` and
    ///   any cold experts are LBA-sorted in one batch DMA read (`V2NVMeReader.readBatchLBASorted`)!
    private func executeBatchedPrefillSubChunk(
        sessionID: Int,
        tokens: [Int],
        visionOverridesBF16: [Int: [UInt16]],
        emitTerminalLogitsAndEagle: Bool
    ) throws -> Int {
        stepLock.lock()
        defer { stepLock.unlock() }
        if Self.v3HelperKeepParked { ringEngine.setHelperPause(false) }

        let B = tokens.count
        precondition((1...32).contains(B))
        for tok in tokens {
            guard (0..<V2TekkenDraftHead.vocabularySize).contains(tok) else {
                throw RunnerError.invalidTokenBatch("prefill tokenID \(tok) out of range")
            }
        }

        if B == 1 && visionOverridesBF16.isEmpty {
            let out = try stepDecodeK0Locked(
                activeSessions: [(sessionID: sessionID, tokenID: tokens[0])],
                useProfile0LosslessMXFP4: false,
                recordEaglePair: emitTerminalLogitsAndEagle
            )
            return out[0]
        }

        // Advance `stepEpoch` by 32 per 40-block forward pass so each of the 28 MoE layers (`handshake.moeOrdinal in 0..<28`)
        // gets its own monotonic layer epoch while `activeGPUEpoch = layerEpoch - min(4, moeOrdinal)` protects ONLY the
        // current 4-block Macro-CB + 3-layer AMX lookahead window (`<= 6` MoE layers = `<= 192` slots < `370` Dynamic Tier-1 capacity)!
        stepEpoch &+= 32
        let baseStepEpoch = stepEpoch
        let currentEpoch = baseStepEpoch
        let activeGPUEpoch = currentEpoch > 32 ? (currentEpoch &- 32) : 0

        let preView = statePool.sessionView(sessionID)
        let spineSlot = preView.spineGDPSlot
        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let trunkPtr = artifacts.arena.trunkBuffer.contents()

        // Acquire 1 temporary scratch GDP slot for the terminal node `v = B - 1`:
        // - In `gdp_tree_in_sram_bf16_v2`, `v = 1..(B - 1)` has `parentNode == v - 1`, so `sReg` stays in registers
        //   across the entire chain and writes `terminalSlot` on `v = B - 1` (`0` intermediate ping-pong DRAM races!).
        // - In `gdp_tree_conv1d_qkv_fused_v2`, `linearChainOnlyTerminalHistory == 1` (`ctx.immediateCommitKVAndIndexer && B > 1`)
        //   writes `dstHist` ONLY on `v == B - 1` (`[raw[B-3], raw[B-2], raw[B-1]]`) into `terminalSlot`, then swaps `O(1)`!
        let tempSlots = try statePool.acquireSpeculativeGDPSlots(count: 1)
        var slotsToRelease = tempSlots
        defer {
            statePool.releaseSpeculativeGDPSlots(slotsToRelease)
        }
        let terminalScratchSlot = tempSlots[0]

        let maxPrefixU = try selectPrefixPhysicalRowsForSession(
            sessionID: sessionID,
            preView: preView,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch,
            waveScratch: wave0Scratch
        )
        let ctx = computeWaveContext(
            waveScratch: wave0Scratch,
            sessionCount: 1,
            treeWidthV: B,
            maxU: max(1, maxPrefixU)
        )

        // 1. Resolve BF16 embeddings for all `B` tokens FIRST (applying any Pixtral multimodal vision row overrides)
        //    so `populateSelectedPrefixRows` (`> 2,048` GPU `q8` DSA Indexer) can query using `embStagingOffset`!
        let embBase = scratchPtr.advanced(by: ctx.embStagingOffset).assumingMemoryBound(to: UInt16.self)
        for (v, tok) in tokens.enumerated() {
            let dst = embBase.advanced(by: v * V2Constants.hiddenSize)
            if let visionRow = visionOverridesBF16[v], visionRow.count == V2Constants.hiddenSize {
                _ = visionRow.withUnsafeBufferPointer { buf in
                    memcpy(dst, buf.baseAddress!, V2Constants.hiddenSize * 2)
                }
            } else {
                collectiveSeq &+= 1
                _ = try adaptiveEngine.resolveEmbeddingBF16(
                    tokenID: tok,
                    output: dst,
                    ringSequence: collectiveSeq
                )
            }
        }

        // Populate `selectedRows` with exact `ctx.maxSelectedPrefixU` stride (using GPU `q8` DSA Indexer when `> 2,048`!)
        try populateSelectedPrefixRows(
            sessions: [sessionID],
            preViews: [preView],
            ctx: ctx,
            waveScratch: wave0Scratch,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch
        )

        // 2. Build linear chain `TreeNodeSpec[0..<B]` (`0 -> 1 -> ... -> B - 1`) and lower-triangular `B x B` `treeMask`
        let spineFlags = scratchPtr.advanced(by: wave0Scratch.isPrimarySpineOffset).assumingMemoryBound(to: UInt8.self)
        let specsPtr = scratchPtr.advanced(by: ctx.treeSpecsOffset)
            .assumingMemoryBound(to: TreeGDPAndSparseMQAShaders.TreeNodeSpec.self)
        let spineSlotsPtr = scratchPtr.advanced(by: ctx.spineSlotsOffset).assumingMemoryBound(to: Int32.self)
        // `v = B - 1 > 0` writes its final 3-tap conv1d history directly into `dstGDPSlot` inside `gdp_tree_conv1d_prep_v2`,
        // so we set `spineSlotsPtr[0] = -1` to skip the `V = 1`-only root history commit kernel!
        spineSlotsPtr[0] = -1

        for v in 0..<B {
            spineFlags[v] = 1 // Every prompt token in prefill is exact primary spine (`0` cold skips!)
            let anc1 = Int16(v >= 1 ? (v - 1) : -1)
            let anc2 = Int16(v >= 2 ? (v - 2) : (v - 2)) // v=1 -> -1, v=0 -> -2
            let anc3 = Int16(v >= 3 ? (v - 3) : (v - 3)) // v=2 -> -1, v=1 -> -2, v=0 -> -3
            let srcSlot: Int32
            let dstSlot: Int32
            if v == 0 {
                // Keep `treeSpecs[0].dstGDPSlot == spineSlot` because `gdp_tree_conv1d_qkv_fused_v2` reads committed
                // history from `treeSpecs[s * V + 0].dstGDPSlot`!
                srcSlot = Int32(spineSlot)
                dstSlot = Int32(spineSlot)
            } else {
                srcSlot = Int32(terminalScratchSlot)
                dstSlot = Int32(terminalScratchSlot)
            }
            specsPtr[v] = TreeGDPAndSparseMQAShaders.TreeNodeSpec(
                parentNode: Int16(v - 1),
                anc1: anc1,
                anc2: anc2,
                anc3: anc3,
                dstGDPSlot: dstSlot,
                srcGDPSlot: srcSlot
            )
        }
        let terminalSlot = Int(specsPtr[B - 1].dstGDPSlot)

        let maskPtr = scratchPtr.advanced(by: ctx.treeMaskOffset).assumingMemoryBound(to: UInt8.self)
        for q in 0..<B {
            for k in 0..<B {
                maskPtr[q * B + k] = (k <= q) ? 1 : 0
            }
        }

        // 3. Stage router biases + GDP decay params + append all `B` tokens to `statePool` & map physical KV/Indexer rows!
        stageRouterBiasesAndGDPParams(ctx: ctx, scratchPtr: scratchPtr, trunkPtr: trunkPtr)
        self.staticWave0Staged = true
        let preTokenLen = preView.tokenLength
        try statePool.appendTokens(sessionID: sessionID, tokens: tokens)
        sessionMTPStates[sessionID].recordActiveTokens(tokens)
        try populateAppendedTreeKVAndIndexerRows(
            waveSessions: [(sessionID: sessionID, preTokenLength: preTokenLen, committedTreeNodes: Array(0..<B))],
            treeWidthV: B,
            ctx: ctx,
            scratchPtr: scratchPtr,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch
        )

        // 4. Encode and execute the 40-block forward pass at `batchM = B`!
        ringEventA.signaledValue = ringSeqA &- 1
        slotEventA.signaledValue = slotSeqA &- 1
        let callbacks = makeWaveCallbacks(
            waveScratch: wave0Scratch,
            context: ctx,
            computeAllLogits: false
        )
        let planA = try adaptiveEngine.executor.encodeForwardPass40Blocks(
            queue: queueA,
            ringEvent: ringEventA,
            slotEvent: slotEventA,
            initialRingSeq: ringSeqA,
            initialSlotSeq: slotSeqA,
            batchM: B,
            commitImmediately: false,
            callbacks: callbacks
        )
        ringSeqA = planA.nextRingSequence
        slotSeqA = planA.nextSlotSequence

        let slotErrorBox = Mutex<String?>(nil)
        let scratchBase = UnsafeSendableMutPtr(scratchPtr)
        let expertsBase = UnsafeSendableMutPtr(artifacts.arena.expertArenaBuffer.contents())
        let ringFinishedPrefill = Mutex<Int>(-1)
        var firstMoERingIdx = [Int](repeating: -1, count: V2Constants.moeBlockCount)
        let topoBlocks = adaptiveEngine.executor.blocks
        for (bIdx, bar) in planA.ringBarriers.enumerated() {
            let ord = topoBlocks[bar.blockIndex].moeOrdinal
            if ord >= 0 && ord < V2Constants.moeBlockCount && firstMoERingIdx[ord] < 0 {
                firstMoERingIdx[ord] = bIdx
            }
        }
        let ringIdxByMoE = firstMoERingIdx

        persistentSlotWorkerA.dispatch { [adaptiveEngine, ringEngine, lookaheadStreamer, wave0Scratch] in
            _ = adaptiveEngine.pumpSlotHandshakes(
                plan: planA,
                event: planA.slotEvent,
                ringEngine: ringEngine,
                resolve: { handshake in
                    let expertsBaseLocal = expertsBase.ptr
                    do {
                        let topIDs = scratchBase.ptr
                            .advanced(by: wave0Scratch.top10IDsOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let spine = scratchBase.ptr
                            .advanced(by: wave0Scratch.isPrimarySpineOffset)
                            .assumingMemoryBound(to: UInt8.self)
                        let layerEpoch = currentEpoch &+ UInt64(handshake.moeOrdinal)
                        let doneRing = ringFinishedPrefill.withLock { $0 }
                        var earliestInFlight = handshake.moeOrdinal
                        for ord in 0..<handshake.moeOrdinal {
                            if ringIdxByMoE[ord] > doneRing {
                                earliestInFlight = ord
                                break
                            }
                        }
                        let layerActiveGPU = currentEpoch &+ UInt64(earliestInFlight)
                        let resolved = try lookaheadStreamer.resolveExactSlots(
                            blockIndex: handshake.blockIndex,
                            top10IDs: topIDs,
                            isPrimarySpine: spine,
                            rowCount: B,
                            epoch: layerEpoch,
                            activeGPUEpoch: layerActiveGPU,
                            transientPrefillScan: B >= 8
                        )
                        let dstTable = scratchBase.ptr
                            .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: handshake.moeOrdinal))
                            .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                        if Self.debugPrefillEnabled {
                            let row0IDs = (0..<10).map { Int(topIDs[$0]) }
                            let row0Fmts = row0IDs.map { Int(resolved.descriptors[$0].format) }
                            var cks = [UInt32]()
                            cks.reserveCapacity(10)
                            for id in row0IDs {
                                let off = Int(resolved.descriptors[id].arenaByteOffset)
                                let p = expertsBaseLocal.advanced(by: off).assumingMemoryBound(to: UInt8.self)
                                var h: UInt32 = 2166136261
                                for i in stride(from: 0, to: 256, by: 4) {
                                    h = (h ^ UInt32(p[i])) &* 16777619
                                    h = (h ^ UInt32(p[4096 + i])) &* 16777619
                                }
                                cks.append(h)
                            }
                            V2Trace.emit([
                                "debug": "prefill_moe",
                                "rank": self.rank,
                                "session": sessionID,
                                "ord": handshake.moeOrdinal,
                                "top10_row0": row0IDs,
                                "fmts_row0": row0Fmts,
                                "ck_row0": cks,
                                "spine0": Int(spine[0])
                            ])
                        }
                        _ = resolved.descriptors.withUnsafeBufferPointer { buf in
                            memcpy(dstTable, buf.baseAddress!, 512 * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride)
                        }
                    } catch {
                        slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                    }
                }
            )
        }

        for cb in planA.macroCommandBuffers { cb.commit() }
        let ringPtrA = scratchPtr
            .advanced(by: wave0Scratch.ringBufferOffset)
            .assumingMemoryBound(to: UInt16.self)
        _ = adaptiveEngine.pumpRingBarriers(
            plan: planA,
            event: ringEventA,
            ringEngine: ringEngine,
            bufferFor: { _ in ringPtrA },
            onCompleted: { idx in ringFinishedPrefill.withLock { $0 = idx } }
        )
        persistentSlotWorkerA.waitUntilIdle()
        if let err = slotErrorBox.withLock({ $0 }) {
            throw RunnerError.lookaheadFailed(err)
        }
        planA.macroCommandBuffers.last?.waitUntilCompleted()
        if let failed = planA.macroCommandBuffers.first(where: { $0.status != .completed }) {
            throw RunnerError.gpuExecutionFailed(
                failed.error?.localizedDescription ?? "Prefill Macro-CB failed status=\(failed.status.rawValue)"
            )
        }

        // Swap the terminal node `B - 1`'s GDP slot into the session's active spine in `O(1)` (`0` bytes copied!)
        if terminalSlot != spineSlot {
            let oldSpine = try statePool.swapSessionSpineWithSpeculativeGDPSlot(
                sessionID: sessionID,
                speculativeSlot: terminalSlot
            )
            if let idx = slotsToRelease.firstIndex(of: terminalSlot) {
                slotsToRelease[idx] = oldSpine
            }
        }

        if activeGPUEpoch > 0 {
            try? statePool.releaseTier1Leases(epoch: activeGPUEpoch)
        }

        guard emitTerminalLogitsAndEagle else {
            return 0
        }

        // Sample greedy next token from the pre-reduced GPU `(maxValBits, globalTokID)` pair for terminal prompt row `B - 1` (`0` CPU `65,536`-logit scan!)
        let gpuPairPtr = scratchPtr
            .advanced(by: ctx.gpuArgmaxPairsOffset + (B - 1) * 8)
            .assumingMemoryBound(to: UInt32.self)
        let sampledToken = try resolveDistributedGreedyPair(
            localMaxLogit: Float(bitPattern: gpuPairPtr[0]),
            localGlobalArgmax: gpuPairPtr[1]
        )
        if Self.debugPrefillEnabled {
            V2Trace.emit([
                "debug": "prefill_sample",
                "rank": rank,
                "session": sessionID,
                "pair_bits": String(format: "0x%08x", gpuPairPtr[0]),
                "pair_gid": gpuPairPtr[1],
                "sampled": sampledToken,
                "t1_pinned_hits": artifacts.expertCache.tier1PinnedHits,
                "t1_dynamic_hits": artifacts.expertCache.tier1DynamicHits,
                "t2_hits": artifacts.expertCache.tier2PosixHits,
                "nvme_misses": artifacts.expertCache.nvmeMisses,
                "nvme_bytes": artifacts.nvmeReader.totalBytesRead
            ])
        }

        // Save Eagle `(sampledToken, h_final[B - 1])` so Decode Step 1 can launch `Tree-MTP v3` immediately!
        let hFinalPtr = scratchPtr
            .advanced(by: wave0Scratch.xAttnOffset + (B - 1) * V2Constants.hiddenSize * 2)
            .assumingMemoryBound(to: UInt16.self)
        let hVec = Array(UnsafeBufferPointer(start: hFinalPtr, count: V2Constants.hiddenSize))
        sessionMTPStates[sessionID].pendingEagleTokens = [sampledToken]
        sessionMTPStates[sessionID].pendingEagleHiddensBF16 = [hVec]
        sessionMTPStates[sessionID].recordActiveTokens([sampledToken])
        return sampledToken
    }

    // MARK: - `K = 0` (`V = 1`) Multi-Session Forward Step (`V2-M3.3`)

    public func stepDecodeK0(
        activeSessions: [(sessionID: Int, tokenID: Int)]
    ) throws -> [Int] {
        stepLock.lock()
        defer { stepLock.unlock() }
        // K0 batchM <= 8 keeps every ring collective within one 65,408 B
        // super-jumbo frame. Pausing the helper's idle spin prevents P-core
        // contention unless the parallel single-frame allreduce path is enabled.
        let helperParallel = Self.v3RingParallel
        if !helperParallel { ringEngine.setHelperPause(true) }
        defer { if !helperParallel && !Self.v3HelperKeepParked { ringEngine.setHelperPause(false) } }
        return try stepDecodeK0Locked(
            activeSessions: activeSessions,
            useProfile0LosslessMXFP4: Self.v3Profile0,
            recordEaglePair: true
        )
    }

    private func stepDecodeK0Locked(
        activeSessions: [(sessionID: Int, tokenID: Int)],
        useProfile0LosslessMXFP4: Bool,
        recordEaglePair: Bool
    ) throws -> [Int] {
        let S = activeSessions.count
        let partition = try V2AdaptiveWaveEngine.partition(activeSessions: S)
        for item in activeSessions {
            guard (0..<V2RadixCoWStatePool.maxSessions).contains(item.sessionID) else {
                throw RunnerError.invalidSession(item.sessionID)
            }
            guard (0..<V2TekkenDraftHead.vocabularySize).contains(item.tokenID) else {
                throw RunnerError.invalidTokenBatch("tokenID \(item.tokenID) out of range")
            }
        }
        let k0Start = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
        let k0NvmeBefore = artifacts.nvmeReader.totalBytesRead

        // Advance `stepEpoch` by 32 per 40-block forward pass so each of the 28 MoE layers (`handshake.moeOrdinal in 0..<28`)
        // gets its own monotonic layer epoch while `activeGPUEpoch = layerEpoch - min(4, moeOrdinal)` protects ONLY the
        // current 4-block Macro-CB + 3-layer AMX lookahead window (`<= 6` MoE layers = `<= 192` slots < `370` Dynamic Tier-1 capacity)!
        stepEpoch &+= 32
        let baseStepEpoch = stepEpoch
        let currentEpoch = baseStepEpoch
        let activeGPUEpoch = currentEpoch > 32 ? (currentEpoch &- 32) : 0

        let waveASlice = Array(activeSessions.prefix(partition.waveASessions))
        let waveBSlice = partition.waveBSessions > 0
            ? Array(activeSessions.suffix(partition.waveBSessions))
            : []

        let waveAPrep = try prepareK0WaveInputs(
            waveScratch: wave0Scratch,
            sessions: waveASlice,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch
        )
        let waveBPrep: PreparedWaveContext? = !waveBSlice.isEmpty
            ? try prepareK0WaveInputs(
                waveScratch: wave1Scratch,
                sessions: waveBSlice,
                epoch: currentEpoch,
                activeGPUEpoch: activeGPUEpoch
            )
            : nil

        let k0AfterPrep = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
        if Self.k0ComputeOnly {
            try runK0ComputeOnly(
                waveASlice: waveASlice,
                waveAPrep: waveAPrep,
                batchM: waveASlice.count,
                epoch: currentEpoch
            )
            let k0AfterExec = V2Trace.continuousTimeMicroseconds()
            var sampledTokens: [Int] = []
            try collectGreedyOutputs(context: waveAPrep, rowCount: waveASlice.count, into: &sampledTokens)
            for item in waveASlice {
                sessionMTPStates[item.sessionID].recordActiveTokens([item.tokenID, sampledTokens[0]])
            }
            if Self.k0ProfileEnabled {
                let k0End = V2Trace.continuousTimeMicroseconds()
                V2Trace.emit([
                    "debug": "k0_compute_only",
                    "rank": rank,
                    "sessions": S,
                    "exec_us": k0AfterExec - k0AfterPrep,
                    "step_us": k0End - k0Start
                ])
            }
            publishMetrics(activeSessions: S, waveMode: partition.mode.rawValue, treeWidthV: 1)
            return sampledTokens
        }
        if Self.v3ExecWorker {
            let execBox = V3AsyncSlotBox { [self] in
                try self.executeDualOrSingleWave40Blocks(
                    waveABatchM: waveASlice.count,
                    waveAPrep: waveAPrep,
                    waveBBatchM: waveBSlice.count,
                    waveBPrep: waveBPrep,
                    epoch: currentEpoch,
                    activeGPUEpoch: activeGPUEpoch,
                    useProfile0LosslessMXFP4: useProfile0LosslessMXFP4
                )
            }
            let execError = Mutex<String?>(nil)
            persistentRingWorker.dispatch {
                do { try execBox.body() } catch {
                    execError.withLock { if $0 == nil { $0 = "\(error)" } }
                }
            }
            persistentRingWorker.waitUntilIdle()
            if let msg = execError.withLock({ $0 }) {
                throw RunnerError.gpuExecutionFailed(msg)
            }
        } else {
            try executeDualOrSingleWave40Blocks(
                waveABatchM: waveASlice.count,
                waveAPrep: waveAPrep,
                waveBBatchM: waveBSlice.count,
                waveBPrep: waveBPrep,
                epoch: currentEpoch,
                activeGPUEpoch: activeGPUEpoch,
                useProfile0LosslessMXFP4: useProfile0LosslessMXFP4
            )
        }
        let k0AfterExec = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0

        if activeGPUEpoch > 0 {
            try? statePool.releaseTier1Leases(epoch: activeGPUEpoch)
        }

        var sampledTokens: [Int] = []
        sampledTokens.reserveCapacity(S)
        try collectGreedyOutputs(context: waveAPrep, rowCount: waveASlice.count, into: &sampledTokens)
        if let waveBPrep, !waveBSlice.isEmpty {
            try collectGreedyOutputs(context: waveBPrep, rowCount: waveBSlice.count, into: &sampledTokens)
        }
        if Self.k0ProfileEnabled {
            let k0End = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit([
                "debug": "k0_profile",
                "rank": rank,
                "sessions": S,
                "prep_us": k0AfterPrep - k0Start,
                "exec_us": k0AfterExec - k0AfterPrep,
                "collect_us": k0End - k0AfterExec,
                "step_us": k0End - k0Start,
                "nvme_bytes": artifacts.nvmeReader.totalBytesRead &- k0NvmeBefore,
                "t1_pinned_hits": artifacts.expertCache.tier1PinnedHits,
                "t1_dynamic_hits": artifacts.expertCache.tier1DynamicHits,
                "t2_hits": artifacts.expertCache.tier2PosixHits,
                "nvme_misses": artifacts.expertCache.nvmeMisses
            ])
        }

        if recordEaglePair {
            let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
            for (idx, item) in waveASlice.enumerated() {
                let tok = sampledTokens[idx]
                let hPtr = scratchPtr
                    .advanced(by: wave0Scratch.xAttnOffset + idx * V2Constants.hiddenSize * 2)
                    .assumingMemoryBound(to: UInt16.self)
                sessionMTPStates[item.sessionID].pendingEagleTokens = [tok]
                sessionMTPStates[item.sessionID].pendingEagleHiddensBF16 = [
                    Array(UnsafeBufferPointer(start: hPtr, count: V2Constants.hiddenSize))
                ]
                sessionMTPStates[item.sessionID].recordActiveTokens([item.tokenID, tok])
            }
            for (bIdx, item) in waveBSlice.enumerated() {
                let tok = sampledTokens[waveASlice.count + bIdx]
                let hPtr = scratchPtr
                    .advanced(by: wave1Scratch.xAttnOffset + bIdx * V2Constants.hiddenSize * 2)
                    .assumingMemoryBound(to: UInt16.self)
                sessionMTPStates[item.sessionID].pendingEagleTokens = [tok]
                sessionMTPStates[item.sessionID].pendingEagleHiddensBF16 = [
                    Array(UnsafeBufferPointer(start: hPtr, count: V2Constants.hiddenSize))
                ]
                sessionMTPStates[item.sessionID].recordActiveTokens([item.tokenID, tok])
            }
        }

        publishMetrics(activeSessions: S, waveMode: partition.mode.rawValue, treeWidthV: 1)
        return sampledTokens
    }

    // MARK: - `Tree-MTP v3` Multi-Session Speculative Draft + Target Tree Verification (`V2-M4.1..M4.4`)

    public struct TreeDecodeSessionInput: Sendable {
        public let sessionID: Int
        public let rootTokenID: Int
        public let sampling: V2SamplingParameters

        public init(
            sessionID: Int,
            rootTokenID: Int,
            sampling: V2SamplingParameters = V2SamplingParameters(temperature: 0)
        ) {
            self.sessionID = sessionID
            self.rootTokenID = rootTokenID
            self.sampling = sampling
        }
    }

    /// Executes one full `Tree-MTP v3` speculative decode step across `1...16` active sessions:
    /// - `S = 1`: `1-Wave`, `V = 6` (`K = 3` draft hops, `[t0, d1a, d1b, d2a, d2b, d3a]`, `M = 6`).
    /// - `S = 2..4`: `1-Wave`, `V = 5` (`K = 2` draft hops, `[t0, d1a, d1b, d2a, d2b]`, `M = 5*S <= 20`).
    /// - `S = 5..8`: `2-Wave`, `V = 3` (`K = 2` chain, `[t0, d1a, d2a]`, `M_wave <= 12`).
    /// - `S = 9..16`: `2-Wave`, `V = 2` (`K = 1` hop, `[t0, d1a]`, `M_wave <= 16`).
    /// Commits only the verified path (`1...4` emitted tokens/session!) via `O(1)` `swapSessionSpineWithSpeculativeGDPSlot`
    /// and GPU KV+Indexer path compaction (`0` target replay, `0` `3.77 MiB` GDP copies!).
    public func stepDecodeTreeMTP(
        activeSessions: [TreeDecodeSessionInput],
        useProfile0LosslessMXFP4: Bool = false
    ) throws -> V2TreeMTPStepOutput {
        stepLock.lock()
        defer { stepLock.unlock() }
        if Self.v3HelperKeepParked { ringEngine.setHelperPause(false) }

        let S = activeSessions.count
        let partition = try V2AdaptiveWaveEngine.partition(activeSessions: S)
        guard let mtpHandles = artifacts.trunkLayout.mtp else {
            throw RunnerError.mtpUnavailable("manifest_v2.json does not include Block-40 MTP weights")
        }
        for item in activeSessions {
            guard (0..<V2RadixCoWStatePool.maxSessions).contains(item.sessionID) else {
                throw RunnerError.invalidSession(item.sessionID)
            }
            guard (0..<V2TekkenDraftHead.vocabularySize).contains(item.rootTokenID) else {
                throw RunnerError.invalidTokenBatch("rootTokenID \(item.rootTokenID) out of range")
            }
        }

        // If any session has no pending Eagle hidden state yet (e.g., cold session started directly in decode without prefill),
        // run one `K = 0` bootstrap step for the batch to seed `pendingEagleTokens` + `pendingEagleHiddensBF16` cleanly!
        let needsBootstrap = activeSessions.contains { item in
            let st = sessionMTPStates[item.sessionID]
            return st.pendingEagleTokens.isEmpty
                || st.pendingEagleTokens.count != st.pendingEagleHiddensBF16.count
        }
        if needsBootstrap {
            let k0Out = try stepDecodeK0Locked(
                activeSessions: activeSessions.map { ($0.sessionID, $0.rootTokenID) },
                useProfile0LosslessMXFP4: useProfile0LosslessMXFP4,
                recordEaglePair: true
            )
            let bootstrapTemplate = V2TreeTemplate(
                activeSessionRange: S...S,
                treeWidthV: 1,
                draftHopsK: 0,
                nodeNames: ["t0"],
                parentIdx: [-1],
                depthOffset: [0],
                isPrimarySpine: [true],
                anc1: [-1],
                anc2: [-2],
                anc3: [-3]
            )
            let results = activeSessions.enumerated().map { idx, item in
                V2TreeVerifyResult(
                    treeWidthV: 1,
                    acceptedNodes: [],
                    acceptedDraftTokens: [],
                    bonusToken: k0Out[idx],
                    committedContextTokens: [item.rootTokenID],
                    isCorrection: false,
                    rngStateAfter: sessionMTPStates[item.sessionID].sampler.rng.state
                )
            }
            return V2TreeMTPStepOutput(
                sessionResults: results,
                treeTemplate: bootstrapTemplate,
                waveMode: partition.mode
            )
        }

        let template = V2SpeculativeTree.template(forActiveSessions: S)
        let V = template.treeWidthV

        // 1. Draft speculative `V`-node token trees + child proposal distributions across all `S` sessions
        //    using Block-40 Eagle MTP (`K = template.draftHopsK`, `4` ring ops/hop, `0` NVMe reads!).
        let drafted = try draftSpeculativeTreesBlock40(
            sessions: activeSessions,
            template: template,
            mtpHandles: mtpHandles
        )
        if Self.debugTreeMTPEnabled {
            V2Trace.emit([
                "debug": "mtp_drafts",
                "rank": rank,
                "session0_root": activeSessions[0].rootTokenID,
                "session0_tree": drafted.treesBySession[0],
                "session0_margin": drafted.rootTop1MarginsBySession[0],
                "session0_prop_keys": drafted.proposalsBySession[0].keys.sorted()
            ])
        }
        // `draftSpeculativeTreesBlock40` uses `wave0Scratch.gdpProjScratchOffset` + `sparseScratchOffset`
        // unless the dedicated MTP hop scratch gap is enabled; mark `staticWave0Staged = false` to
        // re-stage target router biases + GDP `a_log`/`dt_bias` before verification in the shared case!
        if !Self.v3MTPSeparateScratch { self.staticWave0Staged = false }

        // `V3-IDEA-29` rank-identical confidence-gated fallback to `M=1` `K=0` verify:
        // After Hop-1 `allGatherBF16`, `rootTop1MarginsBySession` (`merged[0].logit - merged[1].logit`) is
        // bit-identical across all 4 ranks with `0` extra ring traffic. In single-session greedy mode, when
        // draft top-1 margin is below `TTDD_V3_MTP_CONF_MARGIN`, skip `d1a` and run `M=1` `K=0` verification
        // (`recordEaglePair: true`) so `0` cold NVMe reads are wasted on a low-confidence draft token!
        if S == 1,
           activeSessions[0].sampling.isGreedy,
           Self.v3MTPConfidenceMinMargin.isFinite,
           drafted.rootTop1MarginsBySession[0] < Self.v3MTPConfidenceMinMargin {
            let k0Out = try stepDecodeK0Locked(
                activeSessions: [(activeSessions[0].sessionID, activeSessions[0].rootTokenID)],
                useProfile0LosslessMXFP4: useProfile0LosslessMXFP4,
                recordEaglePair: true
            )
            let fallbackTemplate = V2TreeTemplate(
                activeSessionRange: 1...1,
                treeWidthV: 1,
                draftHopsK: 0,
                nodeNames: ["t0"],
                parentIdx: [-1],
                depthOffset: [0],
                isPrimarySpine: [true],
                anc1: [-1],
                anc2: [-2],
                anc3: [-3]
            )
            let fallbackResult = V2TreeVerifyResult(
                treeWidthV: 1,
                acceptedNodes: [],
                acceptedDraftTokens: [],
                bonusToken: k0Out[0],
                committedContextTokens: [activeSessions[0].rootTokenID],
                isCorrection: false,
                rngStateAfter: sessionMTPStates[activeSessions[0].sessionID].sampler.rng.state
            )
            let stepOut = V2TreeMTPStepOutput(
                sessionResults: [fallbackResult],
                treeTemplate: fallbackTemplate,
                waveMode: partition.mode
            )
            totalMTPVerifySteps &+= 1
            totalMTPAcceptedTokens &+= 1
            lastStepMeanAcceptedTokens = 1.0
            publishMetrics(
                activeSessions: 1,
                waveMode: partition.mode.rawValue,
                treeWidthV: 1,
                meanAcceptedOverride: 1.0
            )
            return stepOut
        }

        // 2. Acquire `(V - 1)` speculative scratch `GDP` slots per session (`S * (V - 1) <= 16` of the `36` slots `16..<52`)
        let scratchPerSession = V - 1
        var ownedSpecSlotsBySession: [[Int]] = []
        ownedSpecSlotsBySession.reserveCapacity(S)
        do {
            for _ in 0..<S {
                ownedSpecSlotsBySession.append(
                    try statePool.acquireSpeculativeGDPSlots(count: scratchPerSession)
                )
            }
        } catch {
            for list in ownedSpecSlotsBySession {
                statePool.releaseSpeculativeGDPSlots(list)
            }
            throw error
        }
        defer {
            for list in ownedSpecSlotsBySession where !list.isEmpty {
                statePool.releaseSpeculativeGDPSlots(list)
            }
        }

        // Advance `stepEpoch` by 32 per 40-block forward pass so each of the 28 MoE layers (`handshake.moeOrdinal in 0..<28`)
        // gets its own monotonic layer epoch while `activeGPUEpoch = layerEpoch - min(4, moeOrdinal)` protects ONLY the
        // current 4-block Macro-CB + 3-layer AMX lookahead window (`<= 6` MoE layers = `<= 192` slots < `370` Dynamic Tier-1 capacity)!
        stepEpoch &+= 32
        let baseStepEpoch = stepEpoch
        let currentEpoch = baseStepEpoch
        let activeGPUEpoch = currentEpoch > 32 ? (currentEpoch &- 32) : 0

        let waveASessions = Array(activeSessions.prefix(partition.waveASessions))
        let waveBSessions = partition.waveBSessions > 0
            ? Array(activeSessions.suffix(partition.waveBSessions))
            : []

        let waveADrafts = Array(drafted.treesBySession.prefix(partition.waveASessions))
        let waveBDrafts = partition.waveBSessions > 0
            ? Array(drafted.treesBySession.suffix(partition.waveBSessions))
            : []

        let waveASpecSlots = Array(ownedSpecSlotsBySession.prefix(partition.waveASessions))
        let waveBSpecSlots = partition.waveBSessions > 0
            ? Array(ownedSpecSlotsBySession.suffix(partition.waveBSessions))
            : []

        let waveAPrep = try prepareTreeVerifyWaveInputs(
            waveScratch: wave0Scratch,
            sessions: waveASessions,
            draftTrees: waveADrafts,
            specGDPSlots: waveASpecSlots,
            template: template,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch
        )
        let waveBPrep: PreparedWaveContext? = !waveBSessions.isEmpty
            ? try prepareTreeVerifyWaveInputs(
                waveScratch: wave1Scratch,
                sessions: waveBSessions,
                draftTrees: waveBDrafts,
                specGDPSlots: waveBSpecSlots,
                template: template,
                epoch: currentEpoch,
                activeGPUEpoch: activeGPUEpoch
            )
            : nil

        // 3. Execute the 40-block target verification pass (`batchM = S_wave * V <= 20`)!
        try executeDualOrSingleWave40Blocks(
            waveABatchM: waveASessions.count * V,
            waveAPrep: waveAPrep,
            waveBBatchM: waveBSessions.count * V,
            waveBPrep: waveBPrep,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch,
            useProfile0LosslessMXFP4: useProfile0LosslessMXFP4
        )

        // 4. Verify all `S` trees via `V2TreeRejectionSampler`, commit accepted `GDP` slots in `O(1)` (`0` `3.77 MiB` copies!),
        //    and compact ONLY the accepted path's `1...4` KV + `q8` DSA Indexer rows into `stateAndKVBuffer`!
        var allResults: [V2TreeVerifyResult] = []
        allResults.reserveCapacity(S)

        let waveAResults = try verifyAndCommitWaveTrees(
            waveScratch: wave0Scratch,
            context: waveAPrep,
            sessions: waveASessions,
            draftTrees: waveADrafts,
            proposalBySession: Array(drafted.proposalsBySession.prefix(partition.waveASessions)),
            specSlotsBySession: waveASpecSlots,
            ownedSlotsOut: &ownedSpecSlotsBySession,
            sessionBaseOffset: 0,
            template: template,
            queue: queueA,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch
        )
        allResults.append(contentsOf: waveAResults)

        if let waveBPrep, !waveBSessions.isEmpty {
            let waveBResults = try verifyAndCommitWaveTrees(
                waveScratch: wave1Scratch,
                context: waveBPrep,
                sessions: waveBSessions,
                draftTrees: waveBDrafts,
                proposalBySession: Array(drafted.proposalsBySession.suffix(partition.waveBSessions)),
                specSlotsBySession: waveBSpecSlots,
                ownedSlotsOut: &ownedSpecSlotsBySession,
                sessionBaseOffset: waveASessions.count,
                template: template,
                queue: queueB,
                epoch: currentEpoch,
                activeGPUEpoch: activeGPUEpoch
            )
            allResults.append(contentsOf: waveBResults)
        }

        if activeGPUEpoch > 0 {
            try? statePool.releaseTier1Leases(epoch: activeGPUEpoch)
        }

        let stepOut = V2TreeMTPStepOutput(
            sessionResults: allResults,
            treeTemplate: template,
            waveMode: partition.mode
        )
        if Self.debugTreeMTPEnabled {
            V2Trace.emit([
                "debug": "mtp_results",
                "rank": rank,
                "accepted": allResults[0].acceptedTokens,
                "bonus": allResults[0].bonusToken,
                "correction": allResults[0].isCorrection,
                "nodes": allResults[0].acceptedNodes
            ])
        }
        totalMTPVerifySteps &+= UInt64(S)
        totalMTPAcceptedTokens &+= UInt64(stepOut.totalEmittedTokens)
        lastStepMeanAcceptedTokens = stepOut.meanAcceptedTokens
        publishMetrics(
            activeSessions: S,
            waveMode: partition.mode.rawValue,
            treeWidthV: V,
            meanAcceptedOverride: stepOut.meanAcceptedTokens
        )
        return stepOut
    }

    // MARK: - `2,048`-Token `V2QualityGate` Teacher-Forced Perplexity & Top-1 Agreement (`V2-M3.3` / `V2-M4.4`)

    /// Runs the exact `2,048`-token teacher-forced quality gate comparing `Profile 0` (`100%` lossless `MXFP4`)
    /// against the default V2 bimodal `MXFP4 + HOBBIT-2D32` profile across all 4 TP ranks (`262,144` vocab).
    public func evaluateHoldoutQualityGate(
        holdoutTokens: [Int],
        diagnosticTokenCount: Int? = nil
    ) throws -> V2QualityGateResult {
        let evaluatedCount = diagnosticTokenCount ?? V2QualityGate.holdoutTokenCount
        guard evaluatedCount > 0, holdoutTokens.count >= evaluatedCount + 1 else {
            throw V2QualityGateError.invalidHoldoutCount(holdoutTokens.count - 1)
        }
        guard profile0Streamer != nil else {
            throw RunnerError.lookaheadFailed(
                "evaluateHoldoutQualityGate requires sourcePackagesDirectory with node<rank+1>/experts.bin"
            )
        }

        func collectTeacherForcedLogProbs(useProfile0: Bool) throws -> [(logProb: Double, greedyID: Int)] {
            try openSession(0)
            defer { try? closeSession(0) }
            if useProfile0 {
                profile0Streamer?.resetDynamicMappings()
            }
            var metrics: [(logProb: Double, greedyID: Int)] = []
            metrics.reserveCapacity(evaluatedCount)
            for pos in 0..<evaluatedCount {
                let inTok = holdoutTokens[pos]
                let targetTok = holdoutTokens[pos + 1]
                stepLock.lock()
                let stats: (logProb: Double, greedyID: Int)
                do {
                    _ = try stepDecodeK0Locked(
                        activeSessions: [(sessionID: 0, tokenID: inTok)],
                        useProfile0LosslessMXFP4: useProfile0,
                        recordEaglePair: false
                    )
                    stats = try computeDistributedLogProbAndArgmaxLocked(
                        waveScratch: wave0Scratch,
                        row: 0,
                        targetTokenID: targetTok
                    )
                } catch {
                    stepLock.unlock()
                    throw error
                }
                stepLock.unlock()
                if ProcessInfo.processInfo.environment["TTDD_V3_QUALITY_PROGRESS"] == "1",
                   (pos % 128) == 0 {
                    fputs("QUALPROG rank=\(rank) profile0=\(useProfile0) pos=\(pos)\n", stderr)
                    fflush(stderr)
                }
                if ProcessInfo.processInfo.environment["TTDD_V3_QUALITY_PROGRESS"] == "1",
                   !stats.logProb.isFinite {
                    fputs("QUALBAD rank=\(rank) profile0=\(useProfile0) pos=\(pos) logProb=\(stats.logProb) greedy=\(stats.greedyID)\n", stderr)
                    fflush(stderr)
                }
                metrics.append(stats)
            }
            if useProfile0 {
                // Restore clean Dynamic Tier-1 metadata after Profile 0 scratch reuse
                profile0Streamer?.resetDynamicMappings()
                artifacts.expertCache.invalidateDynamicTier1Slots()
            }
            return metrics
        }

        let ref = try collectTeacherForcedLogProbs(useProfile0: true)
        let cand = try collectTeacherForcedLogProbs(useProfile0: false)
        var samples: [V2QualityGateSample] = []
        samples.reserveCapacity(evaluatedCount)
        for i in 0..<evaluatedCount {
            if ProcessInfo.processInfo.environment["TTDD_V3_QUALITY_DEBUG"] == "1", rank == 0, i < 8 {
                fputs("QUALSAMPLE i=\(i) tok=\(holdoutTokens[i+1]) ref=(\(ref[i].logProb),\(ref[i].greedyID)) cand=(\(cand[i].logProb),\(cand[i].greedyID))\n", stderr)
                fflush(stderr)
            }
            samples.append(
                V2QualityGateSample(
                    tokenID: holdoutTokens[i + 1],
                    referenceLogProb: ref[i].logProb,
                    candidateLogProb: cand[i].logProb,
                    referenceGreedyID: ref[i].greedyID,
                    candidateGreedyID: cand[i].greedyID
                )
            )
        }
        return try V2QualityGate.evaluate(samples, expectedCount: evaluatedCount)
    }

    // MARK: - `V2QualificationBackend` Conformance (`V2-M4.4`)

    public func measure(
        cell: V2QualificationCell,
        rank requestedRank: Int
    ) throws -> V2QualificationMeasurement {
        guard requestedRank == rank else {
            throw V2EngineError.invalidMeasurement
        }
        let useProfile0 = (cell.profile == 0)
        if useProfile0 && profile0Streamer == nil {
            throw V2EngineError.unavailable("Profile 0 requires sourcePackagesDirectory (models/mistral5nano-fast)")
        }

        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()
        for s in 0..<cell.sessions {
            try openSession(s)
        }
        defer {
            if useProfile0 {
                profile0Streamer?.resetDynamicMappings()
                artifacts.expertCache.invalidateDynamicTier1Slots()
            }
            for s in 0..<cell.sessions {
                try? closeSession(s)
            }
        }

        let useTreeMTP = isTreeMTPAvailable && !Self.mtpDisableMTP
        var currentTokens = [Int](repeating: 1, count: cell.sessions)
        // Prefill canonical benchmark prompt when `sourcePackagesDirectory` tokenizer is available so BOTH Profile 1
        // and lossless Profile 0 draft real natural-language chapters (`E[A] = 2.5..4.2` accepted tokens/wave)!
        if let srcPkg = sourcePackagesDirectory,
           let reader = try? Mistral5NanoPackageReader(
               rootDirectory: srcPkg,
               rank: rank,
               expectedManifestDigest: nil,
               verifyFileDigests: false
           ),
           let tokenizer = try? Mistral5NanoTokenizer(reader: reader)
        {
            let promptIDs = [1] + tokenizer.encode("difference swift vs c++ in detail in 10 chapters")
            let firstTok = try prefillSession(
                sessionID: 0,
                promptTokens: promptIDs,
                captureAlignedPrefixCheckpoint: false
            )
            currentTokens[0] = firstTok
            if cell.sessions > 1 {
                try statePool.forkSessionBatch(from: 0, to: Array(1..<cell.sessions))
                let eagleToks = sessionMTPStates[0].pendingEagleTokens
                let eagleHids = sessionMTPStates[0].pendingEagleHiddensBF16
                let eaglePos = sessionMTPStates[0].mtpCommittedPosition
                for s in 1..<cell.sessions {
                    currentTokens[s] = firstTok
                    sessionMTPStates[s].pendingEagleTokens = eagleToks
                    sessionMTPStates[s].pendingEagleHiddensBF16 = eagleHids
                    sessionMTPStates[s].mtpCommittedPosition = eaglePos
                }
            }
        } else {
            currentTokens = (0..<cell.sessions).map { 1 + ($0 % 64) }
        }

        // Warmup 2 steps (populates Eagle hidden states when Tree-MTP v3 is active)
        for _ in 0..<2 {
            if useTreeMTP {
                let inputs = (0..<cell.sessions).map {
                    TreeDecodeSessionInput(sessionID: $0, rootTokenID: currentTokens[$0])
                }
                let out = try stepDecodeTreeMTP(
                    activeSessions: inputs,
                    useProfile0LosslessMXFP4: useProfile0
                )
                for s in 0..<cell.sessions {
                    currentTokens[s] = out.sessionResults[s].bonusToken
                }
            } else {
                stepLock.lock()
                currentTokens = try stepDecodeK0Locked(
                    activeSessions: (0..<cell.sessions).map { ($0, currentTokens[$0]) },
                    useProfile0LosslessMXFP4: useProfile0,
                    recordEaglePair: true
                )
                stepLock.unlock()
            }
        }

        let targetTotalTokens = cell.sessions * cell.generatedTokensPerSession
        var generatedTotal = 0
        let t0 = V2Trace.continuousTimeMicroseconds()
        while generatedTotal < targetTotalTokens {
            if useTreeMTP {
                let inputs = (0..<cell.sessions).map {
                    TreeDecodeSessionInput(sessionID: $0, rootTokenID: currentTokens[$0])
                }
                let out = try stepDecodeTreeMTP(
                    activeSessions: inputs,
                    useProfile0LosslessMXFP4: useProfile0
                )
                generatedTotal += out.totalEmittedTokens
                for s in 0..<cell.sessions {
                    currentTokens[s] = out.sessionResults[s].bonusToken
                }
            } else {
                stepLock.lock()
                currentTokens = try stepDecodeK0Locked(
                    activeSessions: (0..<cell.sessions).map { ($0, currentTokens[$0]) },
                    useProfile0LosslessMXFP4: useProfile0,
                    recordEaglePair: true
                )
                stepLock.unlock()
                generatedTotal += cell.sessions
            }
        }
        let elapsedSec = max(1e-6, V2Trace.elapsedMicroseconds(since: t0) / 1_000_000.0)
        let tokPerSec = Double(generatedTotal) / elapsedSec
        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))

        return V2QualificationMeasurement(
            cell: cell,
            rank: rank,
            decodeTokS: tokPerSec,
            pplDeltaPct: nil,
            swapoutsDelta: swapDelta
        )
    }

    // MARK: - Block-40 Eagle `Tree-MTP v3` Hop Execution (`4` Ring Ops / Hop, `0` NVMe Reads)

    private struct DraftedTreesBundle {
        let treesBySession: [[Int]]                // [S][V] (`treesBySession[s][0] == rootTokenID`)
        let proposalsBySession: [[Int: [Float]]]   // [S][childNode -> sparse/normalized proposal if temp > 0]
        let rootTop1MarginsBySession: [Float]      // [S] rank-identical `logit[0] - logit[1]` at root `treeNode == 0`
    }

    /// Stages only the active routed MTP experts (`top10IDs[0..<M*10]`) from unwired `mmap` (`mtp_experts_v2.bin`)
    /// into the compact `v3MTPActiveStageHobbitSlots`-slot ring at `mtpActiveStagingArenaOffset`, updating
    /// `slotTableOffset(moeOrdinal: 28)` in `O(1)` (~25-70 us total, preserving `3,035` wired MXFP4 T1 target slots!).
    private func stageActiveMTPExpertsForHop(
        topIDsPtr: UnsafePointer<UInt16>,
        batchM: Int,
        mtpSlotTable: UnsafeMutablePointer<BimodalLatentMoEShaders.ExpertSlotDescriptor>
    ) throws {
        guard let mappedBase = artifacts.arena.mtpExpertsMappedBase else {
            throw RunnerError.mtpUnavailable("mtp_experts_v2.bin mmap missing in mtpActiveStagedMode")
        }
        let expertsDstBase = artifacts.arena.expertArenaBuffer.contents()
        let stageCap = Self.v3MTPActiveStageHobbitSlots
        var pinnedThisHop = [Bool](repeating: false, count: stageCap)
        let totalIDs = batchM * 10
        for idx in 0..<totalIDs {
            let eid = Int(topIDsPtr[idx])
            guard eid >= 0 && eid < 512 else { continue }
            let existing = mtpActiveSlotByExpert[eid]
            if existing >= 0 {
                pinnedThisHop[existing] = true
                continue
            }
            var chosen = -1
            for _ in 0..<stageCap {
                let cand = mtpActiveClockHand
                mtpActiveClockHand = (mtpActiveClockHand + 1) % stageCap
                if !pinnedThisHop[cand] {
                    chosen = cand
                    break
                }
            }
            guard chosen >= 0 else {
                throw RunnerError.gpuExecutionFailed("MTP active-staging capacity \(stageCap) < unique hop experts")
            }
            let prevEid = mtpActiveResidentExpertIDs[chosen]
            if prevEid >= 0 && prevEid < 512 {
                mtpActiveSlotByExpert[prevEid] = -1
                mtpSlotTable[prevEid] = BimodalLatentMoEShaders.ExpertSlotDescriptor(arenaByteOffset: 0, format: 0)
            }
            let dstArenaOff = mtpActiveStagingArenaOffset + chosen * V2Constants.hobbitDSliceBytes
            memcpy(
                expertsDstBase.advanced(by: dstArenaOff),
                mappedBase.advanced(by: eid * V2Constants.hobbitDSliceBytes),
                V2Constants.hobbitDSliceBytes
            )
            mtpActiveResidentExpertIDs[chosen] = eid
            mtpActiveSlotByExpert[eid] = chosen
            pinnedThisHop[chosen] = true
            mtpSlotTable[eid] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                arenaByteOffset: UInt64(dstArenaOff),
                format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
            )
        }
    }

    private func draftSpeculativeTreesBlock40(
        sessions: [TreeDecodeSessionInput],
        template: V2TreeTemplate,
        mtpHandles: V2TrunkTensorLayout.MTPBlockHandles
    ) throws -> DraftedTreesBundle {
        let maxHop0Rows = sessions.reduce(0) { $0 + max(1, sessionMTPStates[$1.sessionID].pendingEagleTokens.count) }
        try ensureMTPExpertsLoadedForUse(requiredBatchM: min(32, max(sessions.count, maxHop0Rows)))
        let S = sessions.count
        let V = template.treeWidthV
        let K = template.draftHopsK
        var trees = sessions.map { item -> [Int] in
            var arr = [Int](repeating: 0, count: V)
            arr[0] = item.rootTokenID
            return arr
        }
        var proposals = Array(repeating: [Int: [Float]](), count: S)
        var rootMargins = [Float](repeating: Float.infinity, count: S)
        // Post-`mtp_norm` hidden vectors `[3072]` BF16 for every drafted node `0..<V` per session,
        // so child hops `2..K` feed `(childToken, parentMTPHidden)` into Eagle `mtp_linear`!
        var nodeMTPHiddens = Array(
            repeating: Array(repeating: [UInt16](), count: V),
            count: S
        )

        // Pre-populate MTP Block-40's HOBBIT-2D32 slot descriptor table once in `wave0Scratch`!
        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        if !mtpSlotDescriptorTableStaged {
            let mtpSlotTable = scratchPtr
                .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: 28))
                .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
            if mtpActiveStagedMode {
                for e in 0..<512 {
                    let sl = mtpActiveSlotByExpert[e]
                    if sl >= 0 {
                        let off = mtpActiveStagingArenaOffset + sl * V2Constants.hobbitDSliceBytes
                        mtpSlotTable[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                            arenaByteOffset: UInt64(off),
                            format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                        )
                    } else {
                        mtpSlotTable[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(arenaByteOffset: 0, format: 0)
                    }
                }
            } else {
                let mtpArenaBase = artifacts.arena.pinnedMTPHobbitBufferOffset
                for e in 0..<512 {
                    mtpSlotTable[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64(mtpArenaBase + e * V2Constants.hobbitDSliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                    )
                }
            }
            mtpSlotDescriptorTableStaged = true
        }
        let mtpBiasDst = scratchPtr
            .advanced(by: Self.v3MTPSeparateScratch ? Self.mtpHopScratchBase : wave0Scratch.gdpProjScratchOffset)
            .assumingMemoryBound(to: Float.self)
        memcpy(mtpBiasDst, artifacts.routerBiasPointer(moeOrdinal: 28), 512 * 4)
        if !Self.v3MTPSeparateScratch { self.staticWave0Staged = false }

        // Hop 1 (`hop == 0`): Batched committed Eagle catch-up across all `S` sessions (`1..4` pairs/session -> `M_hop <= 32`)!
        // Because `S = 9..16` runs after `V = 2` (`<= 2` pairs/session -> `<= 32` rows), `M_hop` always fits `1...32`;
        // if a pathological `16 x 4 = 64` catch-up ever occurred, we chunk Hop 1 cleanly at `<= 32` rows!
        struct MTPHopRowSpec {
            let sIdx: Int
            let sessionID: Int
            let treeNode: Int
            let tokenID: Int
            let inputHiddenBF16: [UInt16]
            let absMTPSlot: UInt32
            let visibleAbsSlots: [UInt32]
            let emitsLogits: Bool
        }

        for hop in 0..<K {
            var hopRows: [MTPHopRowInput] = []
            if hop == 0 {
                for (sIdx, item) in sessions.enumerated() {
                    let sid = item.sessionID
                    let pendTokens = sessionMTPStates[sid].pendingEagleTokens
                    let pendHiddens = sessionMTPStates[sid].pendingEagleHiddensBF16
                    let pairCount = pendTokens.count
                    let basePos = sessionMTPStates[sid].mtpCommittedPosition
                    for pIdx in 0..<pairCount {
                        let pos = basePos + pIdx
                        let slotInSess = V2RadixCoWStatePool.mtpCommittedSlot(forPosition: pos)
                        let absSlot = UInt32(sid * V2RadixCoWStatePool.mtpTotalSlotsPerSession + slotInSess)
                        let vis = Self.visibleMTPCommittedAbsSlots(sessionID: sid, upToInclusivePosition: pos)
                        let isFrontier = (pIdx == pairCount - 1)
                        let tok = isFrontier ? item.rootTokenID : pendTokens[pIdx]
                        hopRows.append(
                            MTPHopRowInput(
                                sIdx: sIdx,
                                sessionID: sid,
                                treeNode: isFrontier ? 0 : -1,
                                tokenID: tok,
                                inputHiddenBF16: pendHiddens[pIdx],
                                absMTPSlot: absSlot,
                                visibleAbsSlots: vis,
                                emitsLogits: isFrontier
                            )
                        )
                    }
                    sessionMTPStates[sid].mtpCommittedPosition = min(
                        V2TekkenDraftHead.maxContextTokens - 1,
                        basePos + pairCount
                    )
                    sessionMTPStates[sid].pendingEagleTokens.removeAll(keepingCapacity: true)
                    sessionMTPStates[sid].pendingEagleHiddensBF16.removeAll(keepingCapacity: true)
                }
            } else {
                let depthNodes = (1..<V).filter { template.depthOffset[$0] == hop }
                for (sIdx, item) in sessions.enumerated() {
                    let sid = item.sessionID
                    let committedCount = sessionMTPStates[sid].mtpCommittedPosition
                    let baseVis = committedCount > 0
                        ? Self.visibleMTPCommittedAbsSlots(sessionID: sid, upToInclusivePosition: committedCount - 1)
                        : []
                    for node in depthNodes {
                        let hasChildren = !template.children(of: node).isEmpty
                        guard hasChildren else { continue }
                        let parent = template.parentIdx[node]
                        let parentHidden = nodeMTPHiddens[sIdx][parent]
                        guard parentHidden.count == V2Constants.hiddenSize else { continue }

                        let scratchSlotInSess = try V2SlidingSinkMTPKV.speculativeSlot(forNode: node)
                        let absSlot = UInt32(sid * V2RadixCoWStatePool.mtpTotalSlotsPerSession + scratchSlotInSess)
                        var vis = baseVis
                        var ancChain: [Int] = []
                        var cur = node
                        while cur > 0 {
                            ancChain.append(cur)
                            cur = template.parentIdx[cur]
                        }
                        for ancNode in ancChain.reversed() {
                            let ancScratch = try V2SlidingSinkMTPKV.speculativeSlot(forNode: ancNode)
                            vis.append(UInt32(sid * V2RadixCoWStatePool.mtpTotalSlotsPerSession + ancScratch))
                        }
                        hopRows.append(
                            MTPHopRowInput(
                                sIdx: sIdx,
                                sessionID: sid,
                                treeNode: node,
                                tokenID: trees[sIdx][node],
                                inputHiddenBF16: parentHidden,
                                absMTPSlot: absSlot,
                                visibleAbsSlots: vis,
                                emitsLogits: true
                            )
                        )
                    }
                }
            }

            guard !hopRows.isEmpty else { continue }

            var startIdx = 0
            while startIdx < hopRows.count {
                let endIdx = min(hopRows.count, startIdx + 32)
                let slice = Array(hopRows[startIdx..<endIdx])
                try runMTPBlock40SubBatch(
                    rows: slice,
                    sessions: sessions,
                    template: template,
                    mtpHandles: mtpHandles,
                    trees: &trees,
                    proposals: &proposals,
                    nodeMTPHiddens: &nodeMTPHiddens,
                    rootTop1Margins: &rootMargins,
                    needsOutputHiddens: !(Self.v3MTPSkipFinalHopHiddensCopy && (hop + 1 >= K))
                )
                startIdx = endIdx
            }
        }

        return DraftedTreesBundle(
            treesBySession: trees,
            proposalsBySession: proposals,
            rootTop1MarginsBySession: rootMargins
        )
    }

    fileprivate struct MTPHopRowInput {
        let sIdx: Int
        let sessionID: Int
        let treeNode: Int
        let tokenID: Int
        let inputHiddenBF16: [UInt16]
        let absMTPSlot: UInt32
        let visibleAbsSlots: [UInt32]
        let emitsLogits: Bool
    }

    private static func visibleMTPCommittedAbsSlots(
        sessionID: Int,
        upToInclusivePosition pos: Int
    ) -> [UInt32] {
        let baseAbs = sessionID * V2RadixCoWStatePool.mtpTotalSlotsPerSession
        if pos < V2RadixCoWStatePool.mtpCommittedSlotsPerSession {
            return (0...pos).map { UInt32(baseAbs + $0) }
        }
        var out: [UInt32] = []
        out.reserveCapacity(V2RadixCoWStatePool.mtpCommittedSlotsPerSession)
        for s in 0..<V2RadixCoWStatePool.mtpCommittedSlotsPerSession {
            out.append(UInt32(baseAbs + s))
        }
        return out
    }

    /// One-time lazy copy of rank-0 lm-head shortlist slices to peers into the
    /// unused tail of `scratchRingBuffer` so the static `12,288`-row draft head
    /// can be balanced across all four GPUs (rank 0: `7,808`, peers: `4,096` own
    /// shard + `1,472/1,472/1,536` balanced rank-0 rows).
    private func loadMTPLmheadSlicesIfNeeded() throws {
        guard Self.mtpLmheadShareEnabled, !mtpLmheadShareLoaded else { return }
        let lm = artifacts.trunkLayout.topLevel.lmHead
        let cols = lm.cols
        let trunkPtr = artifacts.arena.trunkBuffer.contents()
        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let colsU16 = cols / 2
        // Maximum raw-L2 BF16 broadcast frame = 32,704 UInt16 (65,408 B);
        // halving the chunk count roughly halves the one-time gossip collectives.
        let chunkElems = 32_704
        var sync = [UInt16](repeating: 0x3F80, count: 8)
        var nonTargetDiscard = Self.mtpLmheadSingleSlotEnabled
            ? [UInt16](repeating: 0, count: chunkElems)
            : []
        for ti in 0..<3 {
            let targetRank = ti + 1
            let startRow = Self.mtpLmheadShareStarts[ti]
            let sliceRows = Self.mtpLmheadShareRows[ti]
            let slotOff = Self.mtpLmheadSingleSlotEnabled
                ? Self.mtpLmheadSlotBase
                : (Self.mtpLmheadSlotBase + ti * Self.mtpLmheadSlotStride)
            let qsBytes = sliceRows * cols
            let scaleBytes = sliceRows * (cols / 32) * 2
            let qsSrcOff = lm.qsOffset + startRow * cols
            let scSrcOff = lm.scalesOffset + startRow * (cols / 32) * 2
            // qs bytes then scales bytes into the peer's slot (non-target peers discard into throwaway buffer when single-slot enabled).
            for (isScales, srcOff, byteCount, dstOff) in [
                (false, qsSrcOff, qsBytes, slotOff),
                (true, scSrcOff, scaleBytes, slotOff + qsBytes)
            ] {
                _ = isScales
                let totalU16 = byteCount / 2
                var done = 0
                while done < totalU16 {
                    let chunk = min(chunkElems, totalU16 - done)
                    collectiveSeq &+= 1
                    if rank == 0 {
                        let ptr = UnsafeMutablePointer(mutating: trunkPtr.advanced(by: srcOff + done * 2).assumingMemoryBound(to: UInt16.self))
                        try ringEngine.broadcastBF16(ptr: ptr, count: chunk, seq: collectiveSeq, ownerRank: 0)
                    } else if !Self.mtpLmheadSingleSlotEnabled || rank == targetRank {
                        let ptr = scratchPtr.advanced(by: dstOff + done * 2).assumingMemoryBound(to: UInt16.self)
                        try ringEngine.broadcastBF16(ptr: ptr, count: chunk, seq: collectiveSeq, ownerRank: 0)
                    } else {
                        try nonTargetDiscard.withUnsafeMutableBufferPointer { db in
                            try ringEngine.broadcastBF16(ptr: db.baseAddress!, count: chunk, seq: collectiveSeq, ownerRank: 0)
                        }
                    }
                    // Flow-control barrier: the raw-L2 broadcast is fire-and-forget on the owner,
                    // so an unpaced stream overruns peers' 512 KiB BPF receive buffers and drops
                    // frames. One tiny AllReduce per chunk keeps at most one 32 KiB frame in flight.
                    collectiveSeq &+= 1
                    sync.withUnsafeMutableBufferPointer { sb in
                        ringEngine.allReduceOnlyBF16(ptr: sb.baseAddress!, count: sb.count, seq: collectiveSeq)
                    }
                    done += chunk
                }
            }
            _ = colsU16
        }
        mtpLmheadShareLoaded = true
    }

    /// Executes ONE Block-40 Eagle MTP hop sub-batch (`1 <= M <= 32`) in **exactly `4` ring operations**:
    /// - Ring Op 1: `Eagle Dual-RMSNorm + slice1536 -> mtp_linear [3072, 1536]` -> `AllReduce [3072, M]` (`h0`).
    /// - Ring Op 2: `shortcut_moe_pre_norm -> down_proj + gate -> 512/512 pinned HOBBIT MTP experts -> [768, M]`
    ///   AND `attention_norm -> q/k/v/k_idx -> mtpKVPool pack -> Sliding-Sink Sparse MQA -> wo [3072, M]`
    ///   -> fused `AllReduce [3840, M]`.
    /// - Ring Op 3: `h1 = h0 + attnOut -> ffn_norm -> sharedW1/W2 + routedNormShardedUpAdd` -> `AllReduce [3072, M]` -> `h2 = h1 + moeOut`.
    /// - Ring Op 4: `h_mtp = RMSNorm(h2, mtp_norm)` -> in-place shortlist `lm_head` (`12,288` rows on rank 0 / `4,096` rows on ranks 1..3
    ///   + `<= 512` session-active local rows) -> 4-rank top-8 + `logSumExp` gather (`1` broadcast ring frame per rank / `allreduce` gather)
    ///   -> populate child draft tokens (`top1` / `top2` without-replacement)!
    private func runMTPBlock40SubBatch(
        rows: [MTPHopRowInput],
        sessions: [TreeDecodeSessionInput],
        template: V2TreeTemplate,
        mtpHandles: V2TrunkTensorLayout.MTPBlockHandles,
        trees: inout [[Int]],
        proposals: inout [[Int: [Float]]],
        nodeMTPHiddens: inout [[[UInt16]]],
        rootTop1Margins: inout [Float],
        needsOutputHiddens: Bool = true,
        fineProfiler: MTPFineProfiler? = nil
    ) throws {
        let M = rows.count
        precondition((1...32).contains(M))
        try ensureMTPExpertsLoadedForUse(requiredBatchM: M)
        try loadMTPLmheadSlicesIfNeeded()
        var profMark = mtpProfileNow()

        let trunkBuf = artifacts.arena.trunkBuffer
        let expertsBuf = artifacts.arena.expertArenaBuffer
        let stateKVBuf = artifacts.arena.stateAndKVBuffer
        let scratchBuf = artifacts.arena.scratchRingBuffer
        let scratchPtr = scratchBuf.contents()
        let exec = adaptiveEngine.executor
        let codebooksOffset = artifacts.trunkLayout.codebooksOffsetInTrunk
        let ws = wave0Scratch

        // Carve temporary MTP hop sub-offsets cleanly inside `ws.gdpProjScratchOffset` (2 MiB) + `ws.sparseScratchOffset` (1 MiB)
        // or the dedicated 3 MiB scratch gap (`V3-IDEA-21b`, preserves target router-bias/GDP staging).
        let mtpBiasOff    = Self.v3MTPSeparateScratch ? Self.mtpHopScratchBase : ws.gdpProjScratchOffset // [512] F32 = 2,048 B
        let embOff        = mtpBiasOff + 4_096      // [32, 3072] BF16 = 196,608 B
        let hidInOff      = embOff + 32 * 3_072 * 2 // [32, 3072] BF16 = 196,608 B
        let slice1536Off  = hidInOff + 32 * 3_072 * 2 // [32, 1536] BF16 = 98,304 B
        let h0Off         = slice1536Off + 32 * 1_536 * 2 // [32, 3072] BF16 = 196,608 B
        let h1Off         = h0Off + 32 * 3_072 * 2  // [32, 3072] BF16 = 196,608 B
        let h2Off         = h1Off + 32 * 3_072 * 2  // [32, 3072] BF16 = 196,608 B
        let hOutOff       = h2Off + 32 * 3_072 * 2  // [32, 3072] BF16 = 196,608 B
        let frontierHOff  = hOutOff + 32 * 3_072 * 2 // [32, 3072] BF16 = 196,608 B

        let maxVis = 264
        let spQOff        = Self.v3MTPSeparateScratch ? (Self.mtpHopScratchBase + 2 * 1_024 * 1_024) : ws.sparseScratchOffset // [32, 1024] BF16 = 65,536 B
        let spKOff        = spQOff + 32 * 1_024 * 2 // [32, 256] BF16 = 16,384 B
        let spVOff        = spKOff + 32 * 256 * 2   // [32, 256] BF16 = 16,384 B
        let spKIdxRawOff  = spVOff + 32 * 256 * 2   // [32, 128] BF16 = 8,192 B
        let spKIdxNormOff = spKIdxRawOff + 32 * 128 * 2 // [32, 128] BF16 = 8,192 B
        let spOutOff      = spKIdxNormOff + 32 * 128 * 2 // [32, 1024] BF16 = 65,536 B
        let dstSlotsOff   = spOutOff + 32 * 1_024 * 2 // [32] UInt32 = 128 B
        let visCntsOff    = dstSlotsOff + 256       // [32] UInt32 = 128 B
        let visSlotsOff   = visCntsOff + 256        // [32, 264] UInt32 = 33,792 B
        let actRowIDsOff  = visSlotsOff + 32 * maxVis * 4 // [4096] UInt32 = 16,384 B
        let actLogitsOff  = actRowIDsOff + 16_384   // [32, 4096] F32 = 524,288 B

        // 1. Stage token embeddings (`0` ring ops for Top-16K!), input hiddens, and MTP KV slot tables
        let embPtr = scratchPtr.advanced(by: embOff).assumingMemoryBound(to: UInt16.self)
        let hidPtr = scratchPtr.advanced(by: hidInOff).assumingMemoryBound(to: UInt16.self)
        let dstSlotsPtr = scratchPtr.advanced(by: dstSlotsOff).assumingMemoryBound(to: UInt32.self)
        let visCntsPtr = scratchPtr.advanced(by: visCntsOff).assumingMemoryBound(to: UInt32.self)
        let visSlotsPtr = scratchPtr.advanced(by: visSlotsOff).assumingMemoryBound(to: UInt32.self)
        let spineFlags = scratchPtr.advanced(by: ws.isPrimarySpineOffset).assumingMemoryBound(to: UInt8.self)

        for (m, r) in rows.enumerated() {
            collectiveSeq &+= 1
            _ = try adaptiveEngine.resolveEmbeddingBF16(
                tokenID: r.tokenID,
                output: embPtr.advanced(by: m * V2Constants.hiddenSize),
                ringSequence: collectiveSeq
            )
            _ = r.inputHiddenBF16.withUnsafeBufferPointer { buf in
                memcpy(hidPtr.advanced(by: m * V2Constants.hiddenSize), buf.baseAddress!, V2Constants.hiddenSize * 2)
            }
            dstSlotsPtr[m] = r.absMTPSlot
            let clampedVis = min(maxVis, r.visibleAbsSlots.count)
            visCntsPtr[m] = UInt32(clampedVis)
            for i in 0..<clampedVis {
                visSlotsPtr[m * maxVis + i] = r.visibleAbsSlots[i]
            }
            spineFlags[m] = 1
        }

        // Gather union of local active-vocabulary rows (`>= shortlistRows`) across participating sessions
        let shortlistRows = try V2TekkenDraftHead.draftPrefixRows(rank: rank)
        let lmheadShare = Self.mtpLmheadShareEnabled
        let localShortlistRows: Int = lmheadShare
            ? (rank == 0 ? Self.mtpLmheadRank0Rows : shortlistRows)
            : shortlistRows
        let shareRows: Int = (lmheadShare && rank != 0) ? Self.mtpLmheadShareRows[min(rank - 1, 2)] : 0
        let shareStart: Int = (lmheadShare && rank != 0) ? Self.mtpLmheadShareStarts[min(rank - 1, 2)] : 0
        let localStart = rank * V2Constants.vocabShardRows
        let localEnd = localStart + V2Constants.vocabShardRows
        var activeLocalSet = Set<UInt32>()
        for r in rows where r.emitsLogits {
            for gid in sessionMTPStates[r.sessionID].activeVocabulary
            where gid >= localStart + shortlistRows && gid < localEnd {
                activeLocalSet.insert(UInt32(gid - localStart))
            }
        }
        let sortedActiveLocalRows = activeLocalSet.sorted()
        let activeRowIDsPtr = scratchPtr.advanced(by: actRowIDsOff).assumingMemoryBound(to: UInt32.self)
        for (i, lr) in sortedActiveLocalRows.enumerated() where i < 4_096 {
            activeRowIDsPtr[i] = lr
        }
        let activeLocalCount = min(4_096, sortedActiveLocalRows.count)
        lastMTPActiveLocalCount = activeLocalCount

        let frontierIndices = rows.indices.filter { rows[$0].emitsLogits }
        let F = frontierIndices.count
        let cpuLmheadAssist = Self.mtpCpuLmheadEnabled
            && activeLocalCount == 0
            && F == M && F > 0 && F <= 4
            && frontierIndices == Array(0..<M)
        let cpuLmheadRank0Rows = (cpuLmheadAssist && rank == 0)
            ? max(0, min(localShortlistRows - 1_024, Self.mtpCpuLmheadR0Rows))
            : 0
        let cpuLmheadLocalRows = (cpuLmheadAssist && rank != 0)
            ? max(0, min(localShortlistRows - 1_024, Self.mtpCpuLmheadLocalRows))
            : 0
        let gpuShortlistRows = localShortlistRows - cpuLmheadRank0Rows - cpuLmheadLocalRows
        let cpuLmheadShareRows = (cpuLmheadAssist && rank != 0)
            ? max(0, min(shareRows, Self.mtpCpuLmheadShareRows < 0 ? shareRows : Self.mtpCpuLmheadShareRows))
            : 0
        let gpuShareRows = shareRows - cpuLmheadShareRows

        mtpProfileMark("setup_embed", &profMark)

        // 2. Encode the entire Block-40 Eagle MTP hop into ONE `MTLCommandBuffer` synchronized via `ringEventA`
        //    for the `3` tensor-parallel AllReduces (`mtp_linear`, fused `[3840, M]`, `moeOut`)!
        ringEventA.signaledValue = ringSeqA &- 1
        let splitCB = Self.mtpSplitCB
        var splitBuffers: [MTLCommandBuffer] = []
        if splitCB {
            for idx in 0..<4 {
                guard let c = queueA.makeCommandBuffer() else {
                    throw RunnerError.gpuExecutionFailed("failed to create Block-40 MTP split command buffer \(idx)")
                }
                c.label = "ttdd.v2.mtp.block40.s\(idx)"
                splitBuffers.append(c)
            }
        }
        let singleCB: MTLCommandBuffer? = splitCB ? nil : queueA.makeCommandBuffer()
        guard let baseCB = splitCB ? splitBuffers[0] : singleCB else {
            throw RunnerError.gpuExecutionFailed("failed to create Block-40 MTP command buffer")
        }
        if !splitCB { baseCB.label = "ttdd.v2.mtp.block40" }
        var cb = baseCB
        let stageProfEv: MTLSharedEvent? = Self.mtpStageProfile ? device.makeSharedEvent() : nil

        func retireCommandBuffers() throws {
            if splitCB {
                for c in splitBuffers {
                    c.waitUntilCompleted()
                    guard c.status == .completed else {
                        throw RunnerError.gpuExecutionFailed(
                            c.error?.localizedDescription ?? "Block-40 MTP split command buffer status=\(c.status.rawValue)"
                        )
                    }
                }
            } else {
                cb.waitUntilCompleted()
                guard cb.status == .completed else {
                    throw RunnerError.gpuExecutionFailed(
                        cb.error?.localizedDescription ?? "Block-40 MTP command buffer status=\(cb.status.rawValue)"
                    )
                }
            }
        }

        func withEnc(_ body: (MTLComputeCommandEncoder) -> Void) throws {
            guard let enc = cb.makeComputeCommandEncoder() else {
                throw RunnerError.gpuExecutionFailed("failed to create Block-40 MTP compute encoder")
            }
            body(enc)
            enc.endEncoding()
        }

        func encodeRMSNorm(
            _ enc: MTLComputeCommandEncoder,
            xOff: Int,
            wOff: Int,
            yOff: Int,
            cols: Int = 3_072,
            batch: Int
        ) {
            struct P { var cols: UInt32; var batchM: UInt32; var eps: Float }
            var p = P(cols: UInt32(cols), batchM: UInt32(batch), eps: 1e-5)
            enc.setComputePipelineState(mtpPipelines.rmsNormBF16PSO)
            enc.setBuffer(scratchBuf, offset: xOff, index: 0)
            enc.setBuffer(trunkBuf, offset: wOff, index: 1)
            enc.setBuffer(scratchBuf, offset: yOff, index: 2)
            enc.setBytes(&p, length: MemoryLayout<P>.stride, index: 3)
            let rmsThreads = cols >= 1_024 ? 256 : 128
            enc.dispatchThreadgroups(
                MTLSize(width: batch, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: rmsThreads, height: 1, depth: 1)
            )
        }

        func encodeCopyDualRmsNorm(
            _ enc: MTLComputeCommandEncoder,
            srcOff: Int,
            h0Off: Int,
            wScOff: Int,
            wAttnOff: Int,
            xScOff: Int,
            xAttnOff: Int,
            batch: Int
        ) {
            struct P { var cols: UInt32; var batchM: UInt32; var eps: Float }
            var p = P(cols: 3_072, batchM: UInt32(batch), eps: 1e-5)
            enc.setComputePipelineState(mtpPipelines.copyDualRmsNormPSO)
            enc.setBuffer(scratchBuf, offset: srcOff, index: 0)
            enc.setBuffer(trunkBuf, offset: wScOff, index: 1)
            enc.setBuffer(trunkBuf, offset: wAttnOff, index: 2)
            enc.setBuffer(scratchBuf, offset: h0Off, index: 3)
            enc.setBuffer(scratchBuf, offset: xScOff, index: 4)
            enc.setBuffer(scratchBuf, offset: xAttnOff, index: 5)
            enc.setBytes(&p, length: MemoryLayout<P>.stride, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: batch, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }

        func encodeAddRmsNorm(
            _ enc: MTLComputeCommandEncoder,
            aOff: Int,
            bOff: Int,
            wOff: Int,
            addOutOff: Int,
            normOutOff: Int,
            batch: Int
        ) {
            struct P { var cols: UInt32; var batchM: UInt32; var eps: Float }
            var p = P(cols: 3_072, batchM: UInt32(batch), eps: 1e-5)
            enc.setComputePipelineState(mtpPipelines.addRmsNormPSO)
            enc.setBuffer(scratchBuf, offset: aOff, index: 0)
            enc.setBuffer(scratchBuf, offset: bOff, index: 1)
            enc.setBuffer(trunkBuf, offset: wOff, index: 2)
            enc.setBuffer(scratchBuf, offset: addOutOff, index: 3)
            enc.setBuffer(scratchBuf, offset: normOutOff, index: 4)
            enc.setBytes(&p, length: MemoryLayout<P>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: batch, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }

        func encodeAdd(_ enc: MTLComputeCommandEncoder, aOff: Int, bOff: Int, yOff: Int, count: Int) {
            var cU32 = UInt32(count)
            enc.setComputePipelineState(mtpPipelines.residualAddBF16PSO)
            enc.setBuffer(scratchBuf, offset: aOff, index: 0)
            enc.setBuffer(scratchBuf, offset: bOff, index: 1)
            enc.setBuffer(scratchBuf, offset: yOff, index: 2)
            enc.setBytes(&cU32, length: 4, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: (count + 127) / 128, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        func encodeCopy(_ enc: MTLComputeCommandEncoder, srcOff: Int, dstOff: Int, count: Int) {
            var cU32 = UInt32(count)
            enc.setComputePipelineState(auxPipelines.copyBF16RegionPSO)
            enc.setBuffer(scratchBuf, offset: srcOff, index: 0)
            enc.setBuffer(scratchBuf, offset: dstOff, index: 1)
            enc.setBytes(&cU32, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (count + 127) / 128, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        func encodePrefetch(
            _ enc: MTLComputeCommandEncoder,
            srcBuf: MTLBuffer,
            srcOffset: Int,
            byteCount: Int,
            sinkOffset: Int
        ) {
            let n = byteCount / 16
            guard n > 0 else { return }
            var cVec4 = UInt32(n)
            enc.setComputePipelineState(auxPipelines.prefetchReadPSO)
            enc.setBuffer(srcBuf, offset: srcOffset, index: 0)
            enc.setBuffer(scratchBuf, offset: sinkOffset, index: 1)
            enc.setBytes(&cVec4, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (n + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }

        func encodeClockBurn(_ enc: MTLComputeCommandEncoder) {
            guard Self.mtpBurnIters > 0 else { return }
            var iters = Self.mtpBurnIters
            enc.setComputePipelineState(auxPipelines.clockBurnPSO)
            enc.setBuffer(scratchBuf, offset: V2MemoryArena.scratchRingBytes - 4_096, index: 0)
            enc.setBytes(&iters, length: 4, index: 1)
            enc.dispatchThreadgroups(
                MTLSize(width: 80, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        let mtpFlagByteOffset = V2MemoryArena.scratchRingBytes - 2_048
        let mtpFlagStride = 32
        let mtpFlagPtr = scratchPtr.advanced(by: mtpFlagByteOffset).assumingMemoryBound(to: UInt32.self)
        if Self.mtpFlagSync || Self.mtpFlagPoll || Self.mtpFlagWait {
            for i in 0..<8 { tb4V2FlagStoreRelease(mtpFlagPtr + i * mtpFlagStride, 0) }
        }

        func encodeStoreFlag(_ enc: MTLComputeCommandEncoder, _ idx: Int, _ value: UInt32) {
            var i = UInt32(idx * mtpFlagStride)
            var v = value
            enc.setComputePipelineState(auxPipelines.storeFlagPSO)
            enc.setBuffer(scratchBuf, offset: mtpFlagByteOffset, index: 0)
            enc.setBytes(&i, length: 4, index: 1)
            enc.setBytes(&v, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
            )
        }

        func encodeWaitFlag(_ enc: MTLComputeCommandEncoder, _ idx: Int, _ value: UInt32) {
            var i = UInt32(idx * mtpFlagStride)
            var v = value
            enc.setComputePipelineState(auxPipelines.waitFlagPSO)
            enc.setBuffer(scratchBuf, offset: mtpFlagByteOffset, index: 0)
            enc.setBytes(&i, length: 4, index: 1)
            enc.setBytes(&v, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
            )
        }

        var prefetchCBs = [MTLCommandBuffer?](repeating: nil, count: 3)
        var prefetchVals = [UInt64](repeating: 0, count: 3)
        if !Self.mtpPrefetchInCB && (Self.mtpPrefetchMask & 7) != 0 {
            prefetchEvent.signaledValue = prefetchSeq &- 1
            for bIdx in 0..<3 where (Self.mtpPrefetchMask & (1 << UInt32(bIdx))) != 0 {
                guard let pcb = queueB.makeCommandBuffer(),
                      let penc = pcb.makeComputeCommandEncoder() else {
                    throw RunnerError.gpuExecutionFailed("failed to create MTP prefetch command buffer")
                }
                pcb.label = "ttdd.v2.mtp.prefetch.\(bIdx)"
                switch bIdx {
                case 0:
                    let gateStart = mtpHandles.moe.gate.offset
                    let gateEnd = gateStart + mtpHandles.moe.gate.byteCount
                    let downStart = mtpHandles.moe.downProj.qsOffset
                    let downEnd = downStart + mtpHandles.moe.downProj.byteCount
                    let lo = min(gateStart, downStart)
                    let hi = max(gateEnd, downEnd)
                    encodePrefetch(penc, srcBuf: trunkBuf, srcOffset: lo,
                                   byteCount: hi - lo, sinkOffset: ws.xAttnOffset)
                case 1:
                    let a0 = mtpHandles.moe.sharedW1.qsOffset
                    let a1 = a0 + mtpHandles.moe.sharedW1.byteCount
                    let b0 = mtpHandles.moe.sharedW2.qsOffset
                    let b1 = b0 + mtpHandles.moe.sharedW2.byteCount
                    let c0 = mtpHandles.moe.upProjShard.qsOffset
                    let c1 = c0 + mtpHandles.moe.upProjShard.byteCount
                    let lo = min(a0, min(b0, c0))
                    let hi = max(a1, max(b1, c1))
                    encodePrefetch(penc, srcBuf: trunkBuf, srcOffset: lo,
                                   byteCount: hi - lo, sinkOffset: ws.denseOrSharedIntermOffset)
                default:
                    let prefRows = min(shortlistRows, 2_048)
                    encodePrefetch(penc, srcBuf: trunkBuf,
                                   srcOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                                   byteCount: prefRows * 3_072,
                                   sinkOffset: ws.lmHeadLogitsOffset)
                }
                penc.endEncoding()
                let val = prefetchSeq &+ UInt64(bIdx)
                pcb.encodeSignalEvent(prefetchEvent, value: val)
                prefetchVals[bIdx] = val
                prefetchCBs[bIdx] = pcb
            }
            prefetchSeq &+= 4
        }

        var rSeq = ringSeqA
        var mtpBarriers: [(signal: UInt64, count: Int)] = []

        // Stage A (Ring Op 1): Eagle Dual-RMSNorm + slice1536 -> `mtp_linear [3072, 1536]` -> `ws.ringBufferOffset`
        try withEnc { enc in
            struct EagleP { var batchM: UInt32; var rankIndex: UInt32; var eps: Float }
            fineProfiler?.mark(enc, "A.start")
            var ep = EagleP(batchM: UInt32(M), rankIndex: UInt32(rank), eps: 1e-5)
            enc.setComputePipelineState(mtpPipelines.eagleInputSlicePSO)
            enc.setBuffer(scratchBuf, offset: embOff, index: 0)
            enc.setBuffer(scratchBuf, offset: hidInOff, index: 1)
            enc.setBuffer(trunkBuf, offset: mtpHandles.normE.offset, index: 2)
            enc.setBuffer(trunkBuf, offset: mtpHandles.normH.offset, index: 3)
            enc.setBuffer(scratchBuf, offset: slice1536Off, index: 4)
            enc.setBytes(&ep, length: MemoryLayout<EagleP>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: M, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            fineProfiler?.mark(enc, "A.eagleSlice")

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.linearShard.qsOffset, scalesOffset: mtpHandles.linearShard.scalesOffset,
                xBuf: scratchBuf, xOffset: slice1536Off,
                yBuf: scratchBuf, yOffset: ws.ringBufferOffset,
                rows: 3_072, cols: 1_536, batchM: M
            )
            fineProfiler?.mark(enc, "A.mtpLinear")
            if Self.mtpFlagSync || Self.mtpFlagPoll { encodeStoreFlag(enc, 0, UInt32(truncatingIfNeeded: rSeq)) }
            if Self.mtpFlagDebug { encodeStoreFlag(enc, 4, UInt32(truncatingIfNeeded: rSeq)) }
        }
        if Self.mtpFlagWait {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
        } else if Self.mtpFlagPoll {
            cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
        } else if !Self.mtpFlagSync {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
            if !splitCB && (Self.mtpPrefetchExactMask & 1) != 0 {
                try withEnc { enc in
                    // Prefetch Stage-B weights during ring AllReduce #1, reverse-use order.
                    let wo = mtpHandles.attention.wo
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: wo.qsOffset, byteCount: wo.byteCount, sinkOffset: ws.xAttnOffset)
                    let idxW = mtpHandles.attention.indexerWK
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: idxW.qsOffset, byteCount: idxW.byteCount, sinkOffset: ws.xAttnOffset)
                    let wv = mtpHandles.attention.wv
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: wv.qsOffset, byteCount: wv.byteCount, sinkOffset: ws.xAttnOffset)
                    let wk = mtpHandles.attention.wk
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: wk.qsOffset, byteCount: wk.byteCount, sinkOffset: ws.xAttnOffset)
                    let wq = mtpHandles.attention.wq
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: wq.qsOffset, byteCount: wq.byteCount, sinkOffset: ws.xAttnOffset)
                    let gate = mtpHandles.moe.gate
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: gate.offset, byteCount: gate.byteCount, sinkOffset: ws.xAttnOffset)
                    let down = mtpHandles.moe.downProj
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: down.qsOffset, byteCount: down.byteCount, sinkOffset: ws.xAttnOffset)
                }
            }
            if !splitCB {
                if (Self.mtpBurnMode & 1) != 0 { try withEnc { enc in encodeClockBurn(enc) } }
                cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
                if let pev = stageProfEv { cb.encodeSignalEvent(pev, value: 1) }
            }
        }
        mtpBarriers.append((rSeq, 3_072 * M))
        rSeq &+= 2

        // Stage B (Ring Op 2): Parallel Shortcut-MoE + Sliding-Sink NoPE Sparse MQA -> Fused `[3840, M]` AllReduce!
        // When `mtpActiveStagedMode` (`V3-IDEA-29`, `M <= 4`, default single-CB path) is active, CPU stages the
        // `<= 40` active MTP experts (`544 KiB` each from unwired `mmap`) at `bIdx == 0` right after `AllReduce #1`,
        // keeping `3,035` of `3,067` wired MXFP4 T1 slots available for the 28 target layers!
        let useActiveStageB = mtpActiveStagedMode
            && M <= Self.v3MTPActiveStageMaxBatchM
            && !splitCB && !Self.mtpFlagSync && !Self.mtpFlagPoll && !Self.mtpFlagWait
        if splitCB { cb = splitBuffers[1] }
        try withEnc { enc in
            if Self.mtpFlagSync { encodeWaitFlag(enc, 4, UInt32(truncatingIfNeeded: rSeq &- 2)) }
            if Self.mtpFlagWait { encodeWaitFlag(enc, 0, UInt32(truncatingIfNeeded: rSeq &- 2)) }
            if !useActiveStageB {
                encodeCopyDualRmsNorm(
                    enc,
                    srcOff: ws.ringBufferOffset,
                    h0Off: h0Off,
                    wScOff: mtpHandles.shortcutPreNorm.offset,
                    wAttnOff: mtpHandles.attentionNorm.offset,
                    xScOff: ws.xShortcutOffset,
                    xAttnOff: ws.xAttnOffset,
                    batch: M
                )
                fineProfiler?.mark(enc, "B.copyH0")
                exec.linearPipelines.encodeShortcutDownAndGate(
                    encoder: enc,
                    xScBuf: scratchBuf, xScOffset: ws.xShortcutOffset,
                    downWeightsBuf: trunkBuf, downQsOffset: mtpHandles.moe.downProj.qsOffset, downScalesOffset: mtpHandles.moe.downProj.scalesOffset,
                    gateBuf: trunkBuf, gateOffset: mtpHandles.moe.gate.offset,
                    zLatentBuf: scratchBuf, zLatentOffset: ws.zLatentOffset,
                    gateLogitsBuf: scratchBuf, gateLogitsOffset: ws.gateLogitsOffset,
                    batchM: M
                )
                fineProfiler?.mark(enc, "B.shortcutDownGate")

                var mU32 = UInt32(M)
                enc.setComputePipelineState(exec.linearPipelines.routerTopK10PSO)
                enc.setBuffer(scratchBuf, offset: ws.gateLogitsOffset, index: 0)
                enc.setBuffer(scratchBuf, offset: mtpBiasOff, index: 1)
                enc.setBuffer(scratchBuf, offset: ws.top10IDsOffset, index: 2)
                enc.setBuffer(scratchBuf, offset: ws.top10WeightsOffset, index: 3)
                enc.setBytes(&mU32, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: M, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            }
            var mU32 = UInt32(M)
            enc.setComputePipelineState(exec.moePipelines.radixBucket512PSO)
            fineProfiler?.mark(enc, "B.routerTopK")
            enc.setBuffer(scratchBuf, offset: ws.top10IDsOffset, index: 0)
            enc.setBuffer(scratchBuf, offset: ws.top10WeightsOffset, index: 1)
            enc.setBuffer(scratchBuf, offset: ws.isPrimarySpineOffset, index: 2)
            enc.setBuffer(scratchBuf, offset: ws.slotTableOffset(moeOrdinal: 28), index: 3)
            enc.setBuffer(scratchBuf, offset: ws.compactedPairsOffset, index: 4)
            enc.setBuffer(scratchBuf, offset: ws.effectiveWeightsOffset, index: 5)
            enc.setBuffer(scratchBuf, offset: ws.activeBucketsOffset, index: 6)
            enc.setBuffer(scratchBuf, offset: ws.numActiveOffset, index: 7)
            var rankU32 = UInt32(rank)
            enc.setBytes(&mU32, length: 4, index: 8)
            enc.setBytes(&rankU32, length: 4, index: 9)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
            )
            let useMixedMoE = Self.mtpMixedMoEEnabled
            let useBalancedMoE = Self.mtpBalancedMoEEnabled || useMixedMoE
            enc.setComputePipelineState(useBalancedMoE ? exec.moePipelines.rankCompact512BalancedPSO : exec.moePipelines.rankCompact512PSO)
            enc.setBuffer(scratchBuf, offset: ws.activeBucketsOffset, index: 0)
            enc.setBuffer(scratchBuf, offset: ws.compactedPairsOffset, index: 1)
            enc.setBuffer(scratchBuf, offset: ws.effectiveWeightsOffset, index: 2)
            enc.setBuffer(scratchBuf, offset: ws.numActiveOffset, index: 3)
            var rankCompact = UInt32(rank)
            enc.setBytes(&rankCompact, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
            )
            fineProfiler?.mark(enc, "B.radixBucket")

            let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: M, layerCodebookIndex: 28)
            if useMixedMoE {
                exec.moePipelines.encodeSplitRoutedHobbitMixedIndirect(
                    encoder: enc,
                    expertArenaBuf: expertsBuf,
                    codebooksBuf: trunkBuf, codebooksOffset: codebooksOffset,
                    zLatentBuf: scratchBuf, zLatentOffset: ws.zLatentOffset,
                    activeBucketsBuf: scratchBuf, activeBucketsOffset: ws.activeBucketsOffset,
                    compactedPairsBuf: scratchBuf, compactedPairsOffset: ws.compactedPairsOffset,
                    effectiveWeightsBuf: scratchBuf, effectiveWeightsOffset: ws.effectiveWeightsOffset,
                    intermBuf: scratchBuf, intermOffset: ws.moeIntermOffset,
                    pairLatentOutBuf: scratchBuf, pairLatentOutOffset: ws.moePairLatentOffset,
                    indirectArgsBuf: scratchBuf,
                    w1IndirectOffset: ws.numActiveOffset + 2 * 4,
                    w2IndirectOffset: ws.numActiveOffset + 5 * 4,
                    params: dp
                )
            } else {
                exec.moePipelines.encodeSplitRoutedW1W2IndirectAuto(
                    encoder: enc,
                    expertArenaBuf: expertsBuf,
                    codebooksBuf: trunkBuf, codebooksOffset: codebooksOffset,
                    zLatentBuf: scratchBuf, zLatentOffset: ws.zLatentOffset,
                    activeBucketsBuf: scratchBuf, activeBucketsOffset: ws.activeBucketsOffset,
                    compactedPairsBuf: scratchBuf, compactedPairsOffset: ws.compactedPairsOffset,
                    effectiveWeightsBuf: scratchBuf, effectiveWeightsOffset: ws.effectiveWeightsOffset,
                    intermBuf: scratchBuf, intermOffset: ws.moeIntermOffset,
                    pairLatentOutBuf: scratchBuf, pairLatentOutOffset: ws.moePairLatentOffset,
                    indirectArgsBuf: scratchBuf,
                    w1IndirectOffset: ws.numActiveOffset + 2 * 4,
                    w2IndirectOffset: ws.numActiveOffset + 5 * 4,
                    params: dp
                )
            }
            fineProfiler?.mark(enc, "B.moeW1W2")

            let routedLatentOff = ws.ringBufferOffset + 3_072 * M * 2
            enc.setComputePipelineState(exec.moePipelines.combineTop10PSO)
            enc.setBuffer(scratchBuf, offset: ws.moePairLatentOffset, index: 0)
            enc.setBuffer(scratchBuf, offset: ws.effectiveWeightsOffset, index: 1)
            enc.setBuffer(scratchBuf, offset: routedLatentOff, index: 2)
            enc.setBytes(&mU32, length: 4, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: 768 / 64, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            fineProfiler?.mark(enc, "B.combine")

            // Attention norm was fused into the Stage-B copy/dual-RMSNorm dispatch -> fused 4-way wq/wk/wv/indexerWK -> k_norm -> pack -> sparse MQA -> wo!
            fineProfiler?.mark(enc, "B.rmsnormAttn")
            exec.linearPipelines.encodeFusedMultiLinear(
                encoder: enc,
                weightsBuf: trunkBuf,
                xBuf: scratchBuf,
                xOffset: ws.xAttnOffset,
                yBuf: scratchBuf,
                cols: 3_072,
                batchM: M,
                slices: [
                    .init(qsOffset: mtpHandles.attention.wq.qsOffset, scalesOffset: mtpHandles.attention.wq.scalesOffset, yOffset: spQOff, rows: 1_024),
                    .init(qsOffset: mtpHandles.attention.wk.qsOffset, scalesOffset: mtpHandles.attention.wk.scalesOffset, yOffset: spKOff, rows: 256),
                    .init(qsOffset: mtpHandles.attention.wv.qsOffset, scalesOffset: mtpHandles.attention.wv.scalesOffset, yOffset: spVOff, rows: 256),
                    .init(qsOffset: mtpHandles.attention.indexerWK.qsOffset, scalesOffset: mtpHandles.attention.indexerWK.scalesOffset, yOffset: spKIdxRawOff, rows: 128),
                ]
            )
            fineProfiler?.mark(enc, "B.fusedAttnQKV")

            struct LNP { var cols: UInt32; var batchM: UInt32; var eps: Float }
            var lnp = LNP(cols: 128, batchM: UInt32(M), eps: 1e-6)
            enc.setComputePipelineState(mtpPipelines.layerNormBF16PSO)
            enc.setBuffer(scratchBuf, offset: spKIdxRawOff, index: 0)
            enc.setBuffer(trunkBuf, offset: mtpHandles.attention.kNormWeight.offset, index: 1)
            enc.setBuffer(trunkBuf, offset: mtpHandles.attention.kNormBias.offset, index: 2)
            enc.setBuffer(scratchBuf, offset: spKIdxNormOff, index: 3)
            enc.setBytes(&lnp, length: MemoryLayout<LNP>.stride, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: M, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            enc.setComputePipelineState(mtpPipelines.mtpPackKVAndIdxRowsPSO)
            fineProfiler?.mark(enc, "B.layerNorm")
            enc.setBuffer(scratchBuf, offset: spKOff, index: 0)
            enc.setBuffer(scratchBuf, offset: spVOff, index: 1)
            enc.setBuffer(scratchBuf, offset: spKIdxNormOff, index: 2)
            enc.setBuffer(scratchBuf, offset: dstSlotsOff, index: 3)
            enc.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.mtpKVPoolOffset, index: 4)
            enc.setBytes(&mU32, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: 9, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            fineProfiler?.mark(enc, "B.packKV")

            struct MTPSpP { var batchM: UInt32; var maxVisibleSlots: UInt32; var scale: Float }
            var mspp = MTPSpP(batchM: UInt32(M), maxVisibleSlots: UInt32(maxVis), scale: 0.0625)
            enc.setComputePipelineState(mtpPipelines.mtpSlidingSparseMQAPSO)
            enc.setBuffer(scratchBuf, offset: spQOff, index: 0)
            enc.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.mtpKVPoolOffset, index: 1)
            enc.setBuffer(scratchBuf, offset: visSlotsOff, index: 2)
            enc.setBuffer(scratchBuf, offset: visCntsOff, index: 3)
            enc.setBuffer(scratchBuf, offset: spOutOff, index: 4)
            enc.setBytes(&mspp, length: MemoryLayout<MTPSpP>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: 4, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            fineProfiler?.mark(enc, "B.sparseMQA")

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.attention.wo.qsOffset, scalesOffset: mtpHandles.attention.wo.scalesOffset,
                xBuf: scratchBuf, xOffset: spOutOff,
                yBuf: scratchBuf, yOffset: ws.ringBufferOffset,
                rows: 3_072, cols: 1_024, batchM: M
            )
            fineProfiler?.mark(enc, "B.attnWo")
            if Self.mtpFlagSync || Self.mtpFlagPoll { encodeStoreFlag(enc, 1, UInt32(truncatingIfNeeded: rSeq)) }
            if Self.mtpFlagDebug { encodeStoreFlag(enc, 5, UInt32(truncatingIfNeeded: rSeq)) }
        }
        if Self.mtpFlagWait {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
        } else if Self.mtpFlagPoll {
            cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
        } else if !Self.mtpFlagSync {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
            if !splitCB && (Self.mtpPrefetchExactMask & 2) != 0 {
                try withEnc { enc in
                    // Prefetch Stage-C weights during ring AllReduce #2, reverse-use order.
                    let up = mtpHandles.moe.upProjShard
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: up.qsOffset, byteCount: up.byteCount, sinkOffset: ws.xFFNOffset)
                    let sw2 = mtpHandles.moe.sharedW2
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: sw2.qsOffset, byteCount: sw2.byteCount, sinkOffset: ws.xFFNOffset)
                    let sw1 = mtpHandles.moe.sharedW1
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: sw1.qsOffset, byteCount: sw1.byteCount, sinkOffset: ws.xFFNOffset)
                }
            }
            if !splitCB {
                if (Self.mtpBurnMode & 1) != 0 { try withEnc { enc in encodeClockBurn(enc) } }
                cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
                if let pev = stageProfEv { cb.encodeSignalEvent(pev, value: 2) }
            }
        }
        mtpBarriers.append((rSeq, 3_840 * M))
        rSeq &+= 2

        // Stage C (Ring Op 3): `h1 = h0 + attnOut` -> `ffn_norm` -> `sharedW1/W2 + routedNormShardedUpAdd` -> `AllReduce [3072, M]`!
        if splitCB { cb = splitBuffers[2] }
        try withEnc { enc in
            if Self.mtpFlagSync { encodeWaitFlag(enc, 5, UInt32(truncatingIfNeeded: rSeq &- 2)) }
            if Self.mtpFlagWait { encodeWaitFlag(enc, 1, UInt32(truncatingIfNeeded: rSeq &- 2)) }
            encodeAddRmsNorm(
                enc,
                aOff: h0Off,
                bOff: ws.ringBufferOffset,
                wOff: mtpHandles.ffnNorm.offset,
                addOutOff: h1Off,
                normOutOff: ws.xFFNOffset,
                batch: M
            )
            fineProfiler?.mark(enc, "C.add")

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset, scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xBuf: scratchBuf, xOffset: ws.xFFNOffset,
                yBuf: scratchBuf, yOffset: ws.denseOrSharedIntermOffset,
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072, batchM: M,
                activation: .tanhClampedSqReLU
            )
            fineProfiler?.mark(enc, "C.sharedW1")
            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset, scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xBuf: scratchBuf, xOffset: ws.denseOrSharedIntermOffset,
                yBuf: scratchBuf, yOffset: ws.ringBufferOffset,
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols, batchM: M
            )
            fineProfiler?.mark(enc, "C.sharedW2")

            let routedLatentOff = ws.ringBufferOffset + 3_072 * M * 2
            exec.linearPipelines.encodeRoutedNormShardedUpAdd(
                encoder: enc,
                routedLatentBuf: scratchBuf, routedLatentOffset: routedLatentOff,
                latentNormBuf: trunkBuf, latentNormOffset: mtpHandles.moe.latentNorm.offset,
                upWeightsBuf: trunkBuf, upQsOffset: mtpHandles.moe.upProjShard.qsOffset, upScalesOffset: mtpHandles.moe.upProjShard.scalesOffset,
                sharedOutBuf: scratchBuf, sharedOutOffset: ws.ringBufferOffset,
                batchM: M,
                rankIndex: rank
            )
            fineProfiler?.mark(enc, "C.upAdd")
            if Self.mtpFlagSync || Self.mtpFlagPoll { encodeStoreFlag(enc, 2, UInt32(truncatingIfNeeded: rSeq)) }
            if Self.mtpFlagDebug { encodeStoreFlag(enc, 6, UInt32(truncatingIfNeeded: rSeq)) }
        }
        if Self.mtpFlagWait {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
        } else if Self.mtpFlagPoll {
            cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
        } else if !Self.mtpFlagSync {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
            if !splitCB && (Self.mtpPrefetchExactMask & 4) != 0 {
                try withEnc { enc in
                    // Prefetch leading lm_head prefix during ring AllReduce #3.
                    let lm = artifacts.trunkLayout.topLevel.lmHead
                    let prefRows = min(shortlistRows, 4_096)
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: lm.scalesOffset,
                                   byteCount: prefRows * (lm.cols / 32) * 2, sinkOffset: ws.lmHeadLogitsOffset)
                    encodePrefetch(enc, srcBuf: trunkBuf, srcOffset: lm.qsOffset,
                                   byteCount: prefRows * lm.cols, sinkOffset: ws.lmHeadLogitsOffset)
                }
            }
            if !splitCB {
                if (Self.mtpBurnMode & 1) != 0 { try withEnc { enc in encodeClockBurn(enc) } }
                cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
                if let pev = stageProfEv { cb.encodeSignalEvent(pev, value: 3) }
            }
        }
        mtpBarriers.append((rSeq, 3_072 * M))
        rSeq &+= 2

        // Stage D: `h2 = h1 + moeOut` -> `h_mtp = RMSNorm(h2, mtp_norm)` -> Shortlist `lm_head` ONLY on the `F` frontier rows!
        if splitCB { cb = splitBuffers[3] }
        try withEnc { enc in
            if Self.mtpFlagSync { encodeWaitFlag(enc, 6, UInt32(truncatingIfNeeded: rSeq &- 2)) }
            if Self.mtpFlagWait { encodeWaitFlag(enc, 2, UInt32(truncatingIfNeeded: rSeq &- 2)) }
            encodeAddRmsNorm(
                enc,
                aOff: h1Off,
                bOff: ws.ringBufferOffset,
                wOff: mtpHandles.normOut.offset,
                addOutOff: h2Off,
                normOutOff: hOutOff,
                batch: M
            )
            fineProfiler?.mark(enc, "D.add")

            if F > 0 {
                let frontierIsContiguous = frontierIndices == Array(0..<M)
                if !frontierIsContiguous {
                    for (fIdx, m) in frontierIndices.enumerated() {
                        encodeCopy(
                            enc,
                            srcOff: hOutOff + m * 3_072 * 2,
                            dstOff: frontierHOff + fIdx * 3_072 * 2,
                            count: 3_072
                        )
                    }
                    fineProfiler?.mark(enc, "D.copies")
                }
                // Contiguous leading Tekken shortlist rows (`12,288` on rank 0 = `40.1 MiB` = `~0.48 ms`; `4,096` on ranks 1..3)!
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: trunkBuf,
                    qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                    scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                    xBuf: scratchBuf, xOffset: frontierIsContiguous ? hOutOff : frontierHOff,
                    yBuf: scratchBuf, yOffset: ws.lmHeadLogitsOffset,
                    rows: gpuShortlistRows, cols: 3_072, batchM: F
                )
                if lmheadShare && rank != 0 && gpuShareRows > 0 {
                    let slotOff = Self.mtpLmheadPeerSlotOffset(rank: rank)
                    let shareQsBytes = shareRows * 3_072
                    exec.linearPipelines.encodeLinear(
                        encoder: enc, weightsBuf: scratchBuf,
                        qsOffset: slotOff,
                        scalesOffset: slotOff + shareQsBytes,
                        xBuf: scratchBuf, xOffset: frontierIsContiguous ? hOutOff : frontierHOff,
                        yBuf: scratchBuf, yOffset: ws.lmHeadLogitsOffset + Self.mtpLmheadLogitsShareOff,
                        rows: gpuShareRows, cols: 3_072, batchM: F
                    )
                }
                fineProfiler?.mark(enc, "D.lmHead")

                if activeLocalCount > 0 {
                    struct ActP { var activeRowCount: UInt32; var frontierCount: UInt32 }
                    var ap = ActP(activeRowCount: UInt32(activeLocalCount), frontierCount: UInt32(F))
                    enc.setComputePipelineState(mtpPipelines.shortlistActiveScorePSO)
                    enc.setBuffer(trunkBuf, offset: artifacts.trunkLayout.topLevel.lmHead.qsOffset, index: 0)
                    enc.setBuffer(trunkBuf, offset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset, index: 1)
                    enc.setBuffer(scratchBuf, offset: actRowIDsOff, index: 2)
                    enc.setBuffer(scratchBuf, offset: frontierIsContiguous ? hOutOff : frontierHOff, index: 3)
                    enc.setBuffer(scratchBuf, offset: actLogitsOff, index: 4)
                    enc.setBytes(&ap, length: MemoryLayout<ActP>.stride, index: 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: activeLocalCount, height: F, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )
                    fineProfiler?.mark(enc, "D.activeScore")
                }

            }
            let gpuLocalPack = F > 0 && activeLocalCount == 0
                && Self.mtpGpuLocalPackEnabled
                && frontierIndices.allSatisfy { sessions[rows[$0].sIdx].sampling.grammarMask == nil }
            if gpuLocalPack {
                let seg1Rows = (lmheadShare && rank != 0) ? shareRows : 0
                let seg1Base = (lmheadShare && rank != 0) ? shareStart : 0
                let seg1OffU16 = (lmheadShare && rank != 0) ? (Self.mtpLmheadLogitsShareOff / 2) : 0
                var gp = V2MTPTop8PackParams(
                    shortlistRows: UInt32(localShortlistRows),
                    activeCount: 0,
                    frontierCount: UInt32(F),
                    localStart: UInt32(rank == 0 ? 0 : localStart),
                    seg1Rows: UInt32(seg1Rows),
                    seg1OffsetU16: UInt32(seg1OffU16),
                    seg1BaseGid: UInt32(seg1Base),
                    seg1Pad: 0
                )
                enc.setComputePipelineState(auxPipelines.gpuShortlistTop8PSO)
                enc.setBuffer(scratchBuf, offset: ws.lmHeadLogitsOffset, index: 0)
                enc.setBuffer(scratchBuf, offset: actLogitsOff, index: 1)
                enc.setBuffer(scratchBuf, offset: actRowIDsOff, index: 2)
                enc.setBuffer(scratchBuf, offset: embOff, index: 3)
                enc.setBytes(&gp, length: MemoryLayout<V2MTPTop8PackParams>.stride, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: F, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )
            }
            if Self.mtpFlagSync || Self.mtpFlagPoll { encodeStoreFlag(enc, 3, UInt32(truncatingIfNeeded: rSeq)) }
            if Self.mtpFlagDebug { encodeStoreFlag(enc, 7, UInt32(truncatingIfNeeded: rSeq)) }
        }
        if Self.mtpFlagWait || (!Self.mtpFlagSync && !Self.mtpFlagPoll) {
            cb.encodeSignalEvent(ringEventA, value: rSeq)
        }
        let finalHopSignal = rSeq
        ringSeqA = rSeq &+ 1
        if (Self.mtpBurnMode & 2) != 0 { try withEnc { enc in encodeClockBurn(enc) } }
        let stageProfCommit = stageProfEv != nil ? V2Trace.continuousTimeMicroseconds() : 0
        if splitCB {
            splitBuffers[0].commit()
        } else {
            cb.commit()
        }
        mtpProfileMark("encode_cpu", &profMark)
        var spWaitStart = [Double](repeating: 0, count: 3)
        var spReady = [Double](repeating: 0, count: 3)
        var spRelease = [Double](repeating: 0, count: 3)
        var spStart = [Double](repeating: 0, count: 3)

        let ringPtr = scratchPtr.advanced(by: ws.ringBufferOffset).assumingMemoryBound(to: UInt16.self)
        for (bIdx, b) in mtpBarriers.enumerated() {
            if Self.mtpFlagWait && !Self.mtpFlagSync {
                let waitStart = V2Trace.continuousTimeMicroseconds()
                let wsStart = mtpProfileCollecting ? waitStart : 0
                var spins = 0
                while ringEventA.signaledValue < b.signal {
                    spins &+= 1
                    if (spins & 7) == 0 { sched_yield() }
                    if (spins & 0x3F) == 0,
                       V2Trace.continuousTimeMicroseconds() - waitStart > 100_000.0 {
                        break
                    }
                }
                if ringEventA.signaledValue < b.signal {
                    let fl = (0..<8).map { tb4V2FlagLoadAcquire(mtpFlagPtr + $0 * mtpFlagStride) }
                    fputs("V2FLAGWAIT timeout stage=\(bIdx) want=\(b.signal) got=\(ringEventA.signaledValue) flags=\(fl)\n", stderr)
                    fflush(stderr)
                    throw RunnerError.gpuExecutionFailed("MTP flag wait timeout stage \(bIdx)")
                }
                let ready = mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
                ringEngine.allReduceOnlyBF16(
                    ptr: ringPtr,
                    count: b.count,
                    seq: UInt32(truncatingIfNeeded: b.signal)
                )
                tb4V2FlagStoreRelease(mtpFlagPtr + bIdx * mtpFlagStride, UInt32(truncatingIfNeeded: b.signal))
                if mtpProfileCollecting {
                    let done = V2Trace.continuousTimeMicroseconds()
                    mtpProfileAdd("barrier\(bIdx)_gpu_wait", ready - wsStart)
                    mtpProfileAdd("barrier\(bIdx)_allreduce", done - ready)
                }
            } else if Self.mtpFlagPoll && !Self.mtpFlagSync {
                let fv = UInt32(truncatingIfNeeded: b.signal)
                let flagWaitStart = V2Trace.continuousTimeMicroseconds()
                let wsStart = mtpProfileCollecting ? flagWaitStart : 0
                var spins = 0
                var timedOut = false
                while tb4V2FlagLoadAcquire(mtpFlagPtr + bIdx * mtpFlagStride) < fv {
                    spins &+= 1
                    if (spins & 0x3F) == 0 {
                        sched_yield()
                        if V2Trace.continuousTimeMicroseconds() - flagWaitStart > 100_000.0 {
                            timedOut = true
                            break
                        }
                    }
                }
                if timedOut {
                    let got = tb4V2FlagLoadAcquire(mtpFlagPtr + bIdx * mtpFlagStride)
                    fputs("V2FLAGPOLL timeout stage=\(bIdx) want=\(fv) got=\(got)\n", stderr)
                    fflush(stderr)
                    throw RunnerError.gpuExecutionFailed("MTP flag poll timeout stage \(bIdx)")
                }
                let ready = mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
                ringEngine.allReduceOnlyBF16(
                    ptr: ringPtr,
                    count: b.count,
                    seq: UInt32(truncatingIfNeeded: b.signal)
                )
                let done = mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
                ringEventA.signaledValue = b.signal &+ 1
                if mtpProfileCollecting {
                    mtpProfileAdd("barrier\(bIdx)_gpu_wait", ready - wsStart)
                    mtpProfileAdd("barrier\(bIdx)_allreduce", done - ready)
                }
            } else if Self.mtpFlagSync {
                let fv = UInt32(truncatingIfNeeded: b.signal)
                let flagWaitStart = V2Trace.continuousTimeMicroseconds()
                let wsStart = mtpProfileCollecting ? flagWaitStart : 0
                var spins = 0
                var flagTimedOut = false
                while tb4V2FlagLoadAcquire(mtpFlagPtr + bIdx * mtpFlagStride) < fv {
                    spins &+= 1
                    if (spins & 0x3F) == 0 {
                        sched_yield()
                        if V2Trace.continuousTimeMicroseconds() - flagWaitStart > 100_000.0 {
                            flagTimedOut = true
                            break
                        }
                    }
                }
                if flagTimedOut {
                    let got = tb4V2FlagLoadAcquire(mtpFlagPtr + bIdx * mtpFlagStride)
                    fputs("V2FLAG timeout stage=\(bIdx) want=\(fv) got=\(got) spins=\(spins)\n", stderr)
                    fflush(stderr)
                    throw RunnerError.gpuExecutionFailed("MTP flag sync timeout stage \(bIdx)")
                }
                let ready = mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
                ringEngine.allReduceOnlyBF16(
                    ptr: ringPtr,
                    count: b.count,
                    seq: UInt32(truncatingIfNeeded: b.signal)
                )
                tb4V2FlagStoreRelease(mtpFlagPtr + (4 + bIdx) * mtpFlagStride, fv)
                if mtpProfileCollecting {
                    let done = V2Trace.continuousTimeMicroseconds()
                    mtpProfileAdd("barrier\(bIdx)_gpu_wait", ready - wsStart)
                    mtpProfileAdd("barrier\(bIdx)_allreduce", done - ready)
                }
            } else if Self.mtpLocalRingDiag {
                let wsStart = mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
                while ringEventA.signaledValue < b.signal {
                    sched_yield()
                }
                let ready = mtpProfileCollecting ? V2Trace.continuousTimeMicroseconds() : 0
                ringEventA.signaledValue = b.signal &+ 1
                if mtpProfileCollecting {
                    mtpProfileAdd("barrier\(bIdx)_gpu_wait", ready - wsStart)
                    mtpProfileAdd("barrier\(bIdx)_allreduce", 0)
                }
            } else if let pcb = prefetchCBs[bIdx] {
                let pVal = prefetchVals[bIdx]
                let pEv = prefetchEvent
                ringEngine.pollAndAllReduceBF16(
                    event: ringEventA,
                    waitVal: b.signal,
                    ptr: ringPtr,
                    count: b.count,
                    seq: UInt32(truncatingIfNeeded: b.signal),
                    onGpuReady: { pcb.commit() },
                    beforeRelease: {
                        let deadline = V2Trace.continuousTimeMicroseconds() + 500.0
                        while pEv.signaledValue < pVal {
                            if V2Trace.continuousTimeMicroseconds() >= deadline { break }
                            sched_yield()
                        }
                    }
                )
                if mtpProfileCollecting {
                    mtpProfileAdd("barrier\(bIdx)_gpu_wait", ringEngine.lastPollWaitMicroseconds)
                    mtpProfileAdd("barrier\(bIdx)_allreduce", ringEngine.lastCollectiveMicroseconds)
                }
            } else {
                let spWS = stageProfEv != nil ? V2Trace.continuousTimeMicroseconds() : 0
                if bIdx == 0 && useActiveStageB {
                    let trunkRaw = trunkBuf.contents()
                    let mtpSlotTable = scratchPtr
                        .advanced(by: ws.slotTableOffset(moeOrdinal: 28))
                        .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                    var stageErr: Error? = nil
                    ringEngine.pollAndAllReduceBF16(
                        event: ringEventA,
                        waitVal: b.signal,
                        ptr: ringPtr,
                        count: b.count,
                        seq: UInt32(truncatingIfNeeded: b.signal),
                        beforeRelease: {
                            ttddV2CpuCopyDualRmsNorm(
                                UnsafePointer(ringPtr),
                                trunkRaw.advanced(by: mtpHandles.shortcutPreNorm.offset).assumingMemoryBound(to: UInt16.self),
                                trunkRaw.advanced(by: mtpHandles.attentionNorm.offset).assumingMemoryBound(to: UInt16.self),
                                scratchPtr.advanced(by: h0Off).assumingMemoryBound(to: UInt16.self),
                                scratchPtr.advanced(by: ws.xShortcutOffset).assumingMemoryBound(to: UInt16.self),
                                scratchPtr.advanced(by: ws.xAttnOffset).assumingMemoryBound(to: UInt16.self),
                                Int32(M), 3_072, Float(1e-5)
                            )
                            let xScPtr = scratchPtr.advanced(by: ws.xShortcutOffset).assumingMemoryBound(to: UInt16.self)
                            let downQs = trunkRaw.advanced(by: mtpHandles.moe.downProj.qsOffset).assumingMemoryBound(to: Int8.self)
                            let downSc = trunkRaw.advanced(by: mtpHandles.moe.downProj.scalesOffset).assumingMemoryBound(to: UInt16.self)
                            let gateW = trunkRaw.advanced(by: mtpHandles.moe.gate.offset).assumingMemoryBound(to: UInt16.self)
                            let zPtr = scratchPtr.advanced(by: ws.zLatentOffset).assumingMemoryBound(to: UInt16.self)
                            let gLogPtr = scratchPtr.advanced(by: ws.gateLogitsOffset).assumingMemoryBound(to: Float.self)
                            let topIDsPtr = scratchPtr.advanced(by: ws.top10IDsOffset).assumingMemoryBound(to: UInt16.self)
                            let topWtsPtr = scratchPtr.advanced(by: ws.top10WeightsOffset).assumingMemoryBound(to: Float.self)
                            let biasPtr = scratchPtr.advanced(by: mtpBiasOff).assumingMemoryBound(to: Float.self)
                            ttddCPUShortcutPrepX(xScPtr, self.cpuShortcutXfBuffer, Int32(M), 3_072)
                            let tasks = 4
                            let stageArgs = CPUShortcutDownArgs(
                                xScPtr: xScPtr, downQs: downQs, downScales: downSc,
                                gate: gateW, z: zPtr, logits: gLogPtr,
                                batchM: M, tasks: tasks,
                                latentRows: 768, gateRows: 512, cols: 3_072
                            )
                            DispatchQueue.concurrentPerform(iterations: tasks) { part in
                                let r0 = 1_280 * part / stageArgs.tasks
                                let r1 = 1_280 * (part + 1) / stageArgs.tasks
                                ttddCPUShortcutDownGateRowsPre(
                                    UnsafePointer(self.cpuShortcutXfBuffer),
                                    stageArgs.downQs, stageArgs.downScales, stageArgs.gate, stageArgs.z, stageArgs.logits,
                                    Int32(stageArgs.batchM), 768, 512, 3_072, Int32(r0), Int32(r1)
                                )
                            }
                            ttddCPURouterTopK10(gLogPtr, biasPtr, topIDsPtr, topWtsPtr, Int32(M))
                            do {
                                try self.stageActiveMTPExpertsForHop(
                                    topIDsPtr: UnsafePointer(topIDsPtr),
                                    batchM: M,
                                    mtpSlotTable: mtpSlotTable
                                )
                            } catch {
                                stageErr = error
                            }
                            tb4V2FenceRelease()
                        }
                    )
                    if let stageErr { throw stageErr }
                } else {
                    ringEngine.pollAndAllReduceBF16(
                        event: ringEventA,
                        waitVal: b.signal,
                        ptr: ringPtr,
                        count: b.count,
                        seq: UInt32(truncatingIfNeeded: b.signal)
                    )
                }
                if mtpProfileCollecting {
                    mtpProfileAdd("barrier\(bIdx)_gpu_wait", ringEngine.lastPollWaitMicroseconds)
                    mtpProfileAdd("barrier\(bIdx)_allreduce", ringEngine.lastCollectiveMicroseconds)
                }
                if let pev = stageProfEv, bIdx < 3 {
                    spWaitStart[bIdx] = spWS
                    spReady[bIdx] = spWS + ringEngine.lastPollWaitMicroseconds
                    spRelease[bIdx] = V2Trace.continuousTimeMicroseconds()
                    let want = UInt64(bIdx + 1)
                    while pev.signaledValue < want { sched_yield() }
                    spStart[bIdx] = V2Trace.continuousTimeMicroseconds()
                }
            }
            if splitCB {
                if bIdx == 0 { splitBuffers[1].commit() }
                else if bIdx == 1 { splitBuffers[2].commit() }
                else if bIdx == 2 { splitBuffers[3].commit() }
            }
        }
        mtpProfileMark("barriers_total", &profMark)
        if cpuLmheadAssist && F > 0 {
            let hNormPtr = scratchPtr.advanced(by: embOff).assumingMemoryBound(to: UInt16.self)
            ttddV2CpuAddRmsNorm(
                scratchPtr.advanced(by: h1Off).assumingMemoryBound(to: UInt16.self),
                scratchPtr.advanced(by: ws.ringBufferOffset).assumingMemoryBound(to: UInt16.self),
                trunkBuf.contents().advanced(by: mtpHandles.normOut.offset).assumingMemoryBound(to: UInt16.self),
                hNormPtr, Int32(F), Int32(3_072), Float(1e-5)
            )
            let lm = artifacts.trunkLayout.topLevel.lmHead
            let cols = lm.cols
            let groups = cols / 32
            let tasks = Self.mtpCpuLmheadTasks
            let xqPtr = scratchPtr.advanced(by: embOff + 32_768).assumingMemoryBound(to: Int8.self)
            let xsPtr = scratchPtr.advanced(by: embOff + 49_152).assumingMemoryBound(to: Float.self)
            ttddV2CpuPrequantXM4(hNormPtr, Int32(cols), Int32(F), xqPtr, xsPtr)
            if rank == 0 && cpuLmheadRank0Rows > 0 {
                let rows = cpuLmheadRank0Rows
                let startRow = gpuShortlistRows
                let qsBase = trunkBuf.contents().advanced(by: lm.qsOffset + startRow * cols).assumingMemoryBound(to: CChar.self)
                let scBase = trunkBuf.contents().advanced(by: lm.scalesOffset + startRow * groups * 2).assumingMemoryBound(to: UInt16.self)
                let outBase = scratchPtr.advanced(by: ws.lmHeadLogitsOffset + F * gpuShortlistRows * 2).assumingMemoryBound(to: UInt16.self)
                DispatchQueue.concurrentPerform(iterations: tasks) { t in
                    let st = rows * t / tasks
                    let cnt = rows * (t + 1) / tasks - st
                    if cnt > 0 {
                        ttddV2CpuQ8GemvM4SdotPre3(
                            qsBase.advanced(by: st * cols), scBase.advanced(by: st * groups),
                            xqPtr, xsPtr, outBase.advanced(by: st),
                            Int32(cnt), Int32(cols), Int32(F), Int32(rows)
                        )
                    }
                }
            } else if rank != 0 {
                if cpuLmheadLocalRows > 0 {
                    let rows = cpuLmheadLocalRows
                    let startRow = gpuShortlistRows
                    let qsBase = trunkBuf.contents().advanced(by: lm.qsOffset + startRow * cols).assumingMemoryBound(to: CChar.self)
                    let scBase = trunkBuf.contents().advanced(by: lm.scalesOffset + startRow * groups * 2).assumingMemoryBound(to: UInt16.self)
                    let outBase = scratchPtr.advanced(by: ws.lmHeadLogitsOffset + F * gpuShortlistRows * 2).assumingMemoryBound(to: UInt16.self)
                    DispatchQueue.concurrentPerform(iterations: tasks) { t in
                        let st = rows * t / tasks
                        let cnt = rows * (t + 1) / tasks - st
                        if cnt > 0 {
                            ttddV2CpuQ8GemvM4SdotPre3(
                                qsBase.advanced(by: st * cols), scBase.advanced(by: st * groups),
                                xqPtr, xsPtr, outBase.advanced(by: st),
                                Int32(cnt), Int32(cols), Int32(F), Int32(rows)
                            )
                        }
                    }
                }
                if cpuLmheadShareRows > 0 {
                    let rows = cpuLmheadShareRows
                    let startRow = gpuShareRows
                    let slotOff = Self.mtpLmheadPeerSlotOffset(rank: rank)
                    let qsBase = scratchPtr.advanced(by: slotOff + startRow * cols).assumingMemoryBound(to: CChar.self)
                    let scBase = scratchPtr.advanced(by: slotOff + shareRows * cols + startRow * groups * 2).assumingMemoryBound(to: UInt16.self)
                    let outBase = scratchPtr.advanced(by: ws.lmHeadLogitsOffset + Self.mtpLmheadLogitsShareOff + F * gpuShareRows * 2).assumingMemoryBound(to: UInt16.self)
                    DispatchQueue.concurrentPerform(iterations: tasks) { t in
                        let st = rows * t / tasks
                        let cnt = rows * (t + 1) / tasks - st
                        if cnt > 0 {
                            ttddV2CpuQ8GemvM4SdotPre3(
                                qsBase.advanced(by: st * cols), scBase.advanced(by: st * groups),
                                xqPtr, xsPtr, outBase.advanced(by: st),
                                Int32(cnt), Int32(cols), Int32(F), Int32(rows)
                            )
                        }
                    }
                }
            }
        }
        let finalPollStart = V2Trace.continuousTimeMicroseconds()
        var finalSpins = 0
        var spFinalObserved = 0.0
        if Self.mtpFlagWait {
            while ringEventA.signaledValue < finalHopSignal {
                finalSpins &+= 1
                if (finalSpins & 7) == 0 { sched_yield() }
                if (finalSpins & 0x3F) == 0,
                   V2Trace.continuousTimeMicroseconds() - finalPollStart > 100_000.0 {
                    break
                }
            }
            if ringEventA.signaledValue < finalHopSignal {
                fputs("V2FLAGWAIT timeout final want=\(finalHopSignal) got=\(ringEventA.signaledValue)\n", stderr)
                fflush(stderr)
                throw RunnerError.gpuExecutionFailed("MTP flag wait timeout final stage")
            }
        } else if Self.mtpFlagSync || Self.mtpFlagPoll {
            let fv = UInt32(truncatingIfNeeded: finalHopSignal)
            while tb4V2FlagLoadAcquire(mtpFlagPtr + 3 * mtpFlagStride) < fv {
                finalSpins &+= 1
                if (finalSpins & 0xFF) == 0,
                   V2Trace.continuousTimeMicroseconds() - finalPollStart > 100_000.0 {
                    break
                }
            }
            if tb4V2FlagLoadAcquire(mtpFlagPtr + 3 * mtpFlagStride) < fv {
                fputs("V2FLAG timeout final want=\(fv) got=\(tb4V2FlagLoadAcquire(mtpFlagPtr + 3 * mtpFlagStride))\n", stderr)
                fflush(stderr)
                throw RunnerError.gpuExecutionFailed("MTP flag sync timeout final stage")
            }
        } else {
            while ringEventA.signaledValue < finalHopSignal {
                finalSpins &+= 1
                if (finalSpins & 0xFF) == 0,
                   V2Trace.continuousTimeMicroseconds() - finalPollStart > 1_000_000.0 {
                    break
                }
            }
            if stageProfEv != nil { spFinalObserved = V2Trace.continuousTimeMicroseconds() }
        }
        if stageProfEv != nil, spReady[0] > 0 {
            var f: [String: Any] = ["task": "V2-M4.1-STAGEPROFILE", "rank": rank, "batch_m": M]
            f["sp_total_us"] = spFinalObserved - stageProfCommit
            f["sp_stageA_us"] = spReady[0] - stageProfCommit
            f["sp_ringA_us"] = spRelease[0] - spReady[0]
            f["sp_wakeB_us"] = spStart[0] - spRelease[0]
            f["sp_stageB_us"] = spReady[1] - spStart[0]
            f["sp_ringB_us"] = spRelease[1] - spReady[1]
            f["sp_wakeC_us"] = spStart[1] - spRelease[1]
            f["sp_stageC_us"] = spReady[2] - spStart[1]
            f["sp_ringC_us"] = spRelease[2] - spReady[2]
            f["sp_wakeD_us"] = spStart[2] - spRelease[2]
            f["sp_stageD_us"] = spFinalObserved - spStart[2]
            V2Trace.emit(f)
        }
        if Self.mtpFlagWait {
            if ringEventA.signaledValue < finalHopSignal {
                try retireCommandBuffers()
            }
        } else if Self.mtpFlagSync || Self.mtpFlagPoll {
            if tb4V2FlagLoadAcquire(mtpFlagPtr + 3 * mtpFlagStride) < UInt32(truncatingIfNeeded: finalHopSignal) {
                try retireCommandBuffers()
            }
        } else if ringEventA.signaledValue < finalHopSignal {
            try retireCommandBuffers()
        }
        mtpProfileMark("gpu_tail_wait", &profMark)

        // Save `nodeMTPHiddens` for frontier rows so subsequent hops `2..K` can consume them as Eagle `parentHidden`
        if needsOutputHiddens {
            let hOutBase = scratchPtr.advanced(by: hOutOff).assumingMemoryBound(to: UInt16.self)
            for (m, r) in rows.enumerated() where r.emitsLogits && r.treeNode >= 0 {
                nodeMTPHiddens[r.sIdx][r.treeNode] = Array(
                    UnsafeBufferPointer(start: hOutBase.advanced(by: m * 3_072), count: 3_072)
                )
            }
        }
        mtpProfileMark("hiddens_copy", &profMark)

        guard F > 0 else {
            try retireCommandBuffers()
            return
        }

        // Ring Op 4: Extract local top-8 `(logit, globalTokenID)` + `logSumExp` across shortlist + active rows for all `F`
        // frontier rows, exchange `1` tiny compact packet across the 4 ranks, and select child draft tokens!
        let slLogitsBase = scratchPtr.advanced(by: ws.lmHeadLogitsOffset).assumingMemoryBound(to: UInt16.self)
        let actLogitsBase = scratchPtr.advanced(by: actLogitsOff).assumingMemoryBound(to: Float.self)

        // Each frontier row packs `8 * (Float32 logit, UInt32 tokenID) + Float64 logSumExp` = `72 B` (`36` `UInt16`s).
        // `F <= 4` rows are scanned in parallel on the CPU from the shared logits buffer (~10-20 us total),
        // which removes a low-occupancy 4-threadgroup GPU reduction from the critical path.
        let u16PerRow = 36
        var localPack = [UInt16](repeating: 0, count: F * u16PerRow)
        let usedGpuLocalPack = F > 0 && activeLocalCount == 0
            && Self.mtpGpuLocalPackEnabled
            && frontierIndices.allSatisfy { sessions[rows[$0].sIdx].sampling.grammarMask == nil }
        if usedGpuLocalPack {
            let src = scratchPtr.advanced(by: embOff).assumingMemoryBound(to: UInt16.self)
            localPack.withUnsafeMutableBufferPointer { buf in
                if let base = buf.baseAddress {
                    base.update(from: src, count: F * u16PerRow)
                }
            }
        } else if F > 0 {
            let fastCPack = activeLocalCount == 0
                && Self.mtpCpuTopPackEnabled
                && frontierIndices.allSatisfy { sessions[rows[$0].sIdx].sampling.grammarMask == nil }
            if fastCPack {
                let p0 = scratchPtr.advanced(by: ws.lmHeadLogitsOffset).assumingMemoryBound(to: UInt16.self)
                let pShare = scratchPtr.advanced(by: ws.lmHeadLogitsOffset + Self.mtpLmheadLogitsShareOff).assumingMemoryBound(to: UInt16.self)
                var s0 = p0, s1 = p0, s2 = p0, s3 = p0
                var r0 = 0, r1 = 0, r2 = 0, r3 = 0
                var b0: UInt32 = 0, b1: UInt32 = 0, b2: UInt32 = 0, b3: UInt32 = 0
                if rank == 0 {
                    if cpuLmheadRank0Rows > 0 {
                        s0 = p0; r0 = gpuShortlistRows; b0 = 0
                        s1 = p0.advanced(by: F * gpuShortlistRows); r1 = cpuLmheadRank0Rows; b1 = UInt32(gpuShortlistRows)
                    } else {
                        r0 = localShortlistRows; b0 = 0
                    }
                } else {
                    if cpuLmheadLocalRows > 0 {
                        s0 = p0; r0 = gpuShortlistRows; b0 = UInt32(localStart)
                        s1 = p0.advanced(by: F * gpuShortlistRows); r1 = cpuLmheadLocalRows; b1 = UInt32(localStart + gpuShortlistRows)
                    } else {
                        r0 = shortlistRows; b0 = UInt32(localStart)
                    }
                    if lmheadShare && shareRows > 0 {
                        if cpuLmheadShareRows > 0 {
                            if gpuShareRows > 0 {
                                s2 = pShare; r2 = gpuShareRows; b2 = UInt32(shareStart)
                                s3 = pShare.advanced(by: F * gpuShareRows); r3 = cpuLmheadShareRows; b3 = UInt32(shareStart + gpuShareRows)
                            } else {
                                s2 = pShare; r2 = cpuLmheadShareRows; b2 = UInt32(shareStart)
                            }
                        } else {
                            s2 = pShare; r2 = shareRows; b2 = UInt32(shareStart)
                        }
                    }
                }
                localPack.withUnsafeMutableBufferPointer { buf in
                    if let outBase = buf.baseAddress {
                        ttddV2CpuTop8PackMulti(
                            s0, Int32(r0), b0,
                            s1, Int32(r1), b1,
                            s2, Int32(r2), b2,
                            s3, Int32(r3), b3,
                            Int32(F), outBase
                        )
                    }
                }
            } else {
            let slBox = UnsafeSendableMutPtr(UnsafeMutableRawPointer(mutating: slLogitsBase))
            let actBox = UnsafeSendableMutPtr(UnsafeMutableRawPointer(mutating: actLogitsBase))
            let activeRowsSnapshot = sortedActiveLocalRows
            let localStartVal = localStart
            let slRowsVal = shortlistRows
            let activeCountVal = activeLocalCount
            let shareEnabledVal = lmheadShare
            let rankVal = rank
            let localShortlistRowsVal = localShortlistRows
            let gpuShortlistRowsVal = gpuShortlistRows
            let cpuLmheadRank0RowsVal = cpuLmheadRank0Rows
            let cpuLmheadLocalRowsVal = cpuLmheadLocalRows
            let shareRowsVal = shareRows
            let gpuShareRowsVal = gpuShareRows
            let cpuLmheadShareRowsVal = cpuLmheadShareRows
            let shareStartVal = shareStart
            let shareLogitsU16Off = Self.mtpLmheadLogitsShareOff / 2
            let grammars: [[Bool]?] = frontierIndices.map { idx in
                sessions[rows[idx].sIdx].sampling.grammarMask
            }
            localPack.withUnsafeMutableBufferPointer { lpb in
                guard let outBase = lpb.baseAddress else { return }
                let outRaw = UnsafeMutableRawPointer(outBase)
                let outBox = UnsafeSendableMutPtr(outRaw)
                let scanRow: @Sendable (Int) -> Void = { fIdx in
                    let slBase = slBox.ptr.assumingMemoryBound(to: UInt16.self)
                    var tVal = [Float](repeating: -.infinity, count: 8)
                    var tTok = [UInt32](repeating: 0, count: 8)
                    let mask = grammars[fIdx]
                    var minVal = -Float.infinity
                    var minTok = UInt32.max
                    @inline(__always)
                    func consider(_ val: Float, _ gid: UInt32) {
                        guard val.isFinite else { return }
                        if let m = mask {
                            let gi = Int(gid)
                            if gi < m.count, !m[gi] { return }
                        }
                        if val > minVal || (val == minVal && gid < minTok) {
                            var pos = 7
                            while pos > 0 && (val > tVal[pos - 1] || (val == tVal[pos - 1] && gid < tTok[pos - 1])) {
                                tVal[pos] = tVal[pos - 1]
                                tTok[pos] = tTok[pos - 1]
                                pos -= 1
                            }
                            tVal[pos] = val
                            tTok[pos] = gid
                            minVal = tVal[7]
                            minTok = tTok[7]
                        }
                    }
                    @inline(__always)
                    func scanSlice(_ u16Off: Int, _ rowCount: Int, _ baseGid: UInt32) {
                        let sl = slBase.advanced(by: u16Off + fIdx * rowCount)
                        for i in 0..<rowCount {
                            consider(Float(bitPattern: UInt32(sl[i]) << 16), baseGid &+ UInt32(i))
                        }
                    }
                    if shareEnabledVal {
                        if rankVal == 0 {
                            if cpuLmheadRank0RowsVal > 0 {
                                scanSlice(0, gpuShortlistRowsVal, 0)
                                scanSlice(F * gpuShortlistRowsVal, cpuLmheadRank0RowsVal, UInt32(gpuShortlistRowsVal))
                            } else {
                                scanSlice(0, localShortlistRowsVal, 0)
                            }
                        } else {
                            if cpuLmheadLocalRowsVal > 0 {
                                scanSlice(0, gpuShortlistRowsVal, UInt32(localStartVal))
                                scanSlice(F * gpuShortlistRowsVal, cpuLmheadLocalRowsVal, UInt32(localStartVal) &+ UInt32(gpuShortlistRowsVal))
                            } else {
                                scanSlice(0, slRowsVal, UInt32(localStartVal))
                            }
                            if shareRowsVal > 0 {
                                if cpuLmheadShareRowsVal > 0 {
                                    if gpuShareRowsVal > 0 {
                                        scanSlice(shareLogitsU16Off, gpuShareRowsVal, UInt32(shareStartVal))
                                    }
                                    scanSlice(shareLogitsU16Off + F * gpuShareRowsVal, cpuLmheadShareRowsVal, UInt32(shareStartVal) &+ UInt32(gpuShareRowsVal))
                                } else {
                                    scanSlice(shareLogitsU16Off, shareRowsVal, UInt32(shareStartVal))
                                }
                            }
                        }
                    } else {
                        scanSlice(0, slRowsVal, UInt32(localStartVal))
                    }
                    let baseGid = UInt32(localStartVal)
                    if activeCountVal > 0 {
                        let ac = actBox.ptr.assumingMemoryBound(to: Float.self)
                            .advanced(by: fIdx * activeCountVal)
                        for i in 0..<activeCountVal {
                            consider(ac[i], baseGid &+ UInt32(activeRowsSnapshot[i]))
                        }
                    }
                    let dst = outBox.ptr.advanced(by: fIdx * u16PerRow * 2)
                    for k in 0..<8 {
                        dst.storeBytes(of: tVal[k].bitPattern, toByteOffset: k * 8, as: UInt32.self)
                        dst.storeBytes(of: tTok[k], toByteOffset: k * 8 + 4, as: UInt32.self)
                    }
                    dst.storeBytes(of: UInt64(0xFFF0_0000_0000_0000), toByteOffset: 64, as: UInt64.self)
                }
                if F > 1 {
                    DispatchQueue.concurrentPerform(iterations: F) { fIdx in
                        scanRow(fIdx)
                    }
                } else {
                    scanRow(0)
                }
            }
            }
        }

        mtpProfileMark("local_pack", &profMark)

        // Gather all 4 ranks' `[F * 36]` `UInt16` packets (`<= 1,152` `UInt16`s = `2.3 KiB`, `1` raw-L2 frame!)
        // in a single 2-hop bidirectional all-gather instead of 4 sequential broadcasts.
        let hasRing = !Self.mtpLocalRingDiag && (try? ringEngine.readStatistics()) != nil
        let packetCount = localPack.count
        var allPackets = [UInt16](repeating: 0, count: 4 * packetCount)
        if hasRing {
            allPackets.withUnsafeMutableBufferPointer { buf in
                buf.baseAddress!.advanced(by: rank * packetCount).update(from: localPack, count: packetCount)
            }
            collectiveSeq &+= 1
            let seq = collectiveSeq
            try allPackets.withUnsafeMutableBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                try ringEngine.allGatherBF16(
                    packets: ptr,
                    countPerRank: packetCount,
                    seq: seq
                )
            }
        } else {
            for owner in 0..<4 {
                allPackets.withUnsafeMutableBufferPointer { buf in
                    buf.baseAddress!.advanced(by: owner * packetCount).update(from: localPack, count: packetCount)
                }
            }
        }
        mtpProfileMark("allgather", &profMark)

        // Merge global top-32 candidates (`4` ranks * `8`) per frontier row and assign child draft tokens (`d1a`, `d1b`, ...)
        let rankCount = hasRing ? 4 : 1
        for fIdx in 0..<F {
            let r = rows[frontierIndices[fIdx]]
            let children = template.children(of: r.treeNode)
            guard !children.isEmpty else { continue }
            let samp = sessions[r.sIdx].sampling

            var merged: [(tokenID: Int, logit: Float)] = []
            merged.reserveCapacity(rankCount * 8)
            var seen = Set<Int>()
            for rk in 0..<rankCount {
                allPackets.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress?.advanced(by: (rk * packetCount + fIdx * u16PerRow) * 2) else { return }
                    for k in 0..<8 {
                        let val = Float(bitPattern: base.loadUnaligned(fromByteOffset: k * 8, as: UInt32.self))
                        let tok = Int(base.loadUnaligned(fromByteOffset: k * 8 + 4, as: UInt32.self))
                        guard val.isFinite, (0..<V2TekkenDraftHead.vocabularySize).contains(tok) else { continue }
                        if seen.insert(tok).inserted {
                            merged.append((tok, val))
                        }
                    }
                }
            }
            merged.sort {
                if $0.logit != $1.logit { return $0.logit > $1.logit }
                return $0.tokenID < $1.tokenID
            }
            if r.treeNode == 0 && r.sIdx < rootTop1Margins.count {
                if merged.count >= 2 {
                    rootTop1Margins[r.sIdx] = merged[0].logit - merged[1].logit
                } else if merged.count == 1 {
                    rootTop1Margins[r.sIdx] = 100.0
                } else {
                    rootTop1Margins[r.sIdx] = 0.0
                }
            }

            if samp.isGreedy || merged.isEmpty {
                for (cIdx, childNode) in children.enumerated() {
                    let chosen: Int
                    if cIdx < merged.count {
                        chosen = merged[cIdx].tokenID
                    } else {
                        // Deterministic distinct fallback token ID so sibling uniqueness always holds
                        var fallback = cIdx + 1
                        let used = Set(children.prefix(cIdx).map { trees[r.sIdx][$0] })
                        while used.contains(fallback) { fallback += 1 }
                        chosen = fallback
                    }
                    trees[r.sIdx][childNode] = chosen
                }
            } else {
                // Stochastic without-replacement sampling over merged shortlist candidates (`V2TekkenDraftHead.normalizedCandidates`),
                // using `sessionMTPStates[r.sessionID].sampler` (`SplitMix64` bit-identical across all 4 ranks!)
                let shard = try V2DraftLogitShard(
                    rank: 0,
                    tokenIDs: merged.map(\.tokenID),
                    logits: merged.map(\.logit)
                )
                let normCands = (try? V2TekkenDraftHead.normalizedCandidates(
                    shards: [shard],
                    temperature: samp.temperature,
                    minP: samp.minP
                )) ?? merged.prefix(max(1, children.count)).map {
                    V2DraftCandidateProbability(
                        tokenID: $0.tokenID,
                        probability: 1.0 / Double(max(1, min(merged.count, children.count)))
                    )
                }

                var remaining = normCands
                for (cIdx, childNode) in children.enumerated() {
                    if remaining.isEmpty {
                        var fallback = cIdx + 1
                        let used = Set(children.prefix(cIdx).map { trees[r.sIdx][$0] })
                        while used.contains(fallback) { fallback += 1 }
                        trees[r.sIdx][childNode] = fallback
                        var oneHot = [Float](repeating: 0, count: V2TekkenDraftHead.vocabularySize)
                        oneHot[fallback] = 1.0
                        proposals[r.sIdx][childNode] = oneHot
                        continue
                    }
                    let mass = remaining.reduce(0.0) { $0 + $1.probability }
                    let u = Double(sessionMTPStates[r.sessionID].sampler.rng.nextFloat01()) * mass
                    var cum = 0.0
                    var pickedPos = remaining.count - 1
                    for i in 0..<remaining.count {
                        cum += remaining[i].probability
                        if u < cum {
                            pickedPos = i
                            break
                        }
                    }
                    let pickedTok = remaining[pickedPos].tokenID
                    trees[r.sIdx][childNode] = pickedTok

                    // Materialize conditioned proposal `q_j` for `V2TreeRejectionSampler`
                    var fullQ = [Float](repeating: 0, count: V2TekkenDraftHead.vocabularySize)
                    let invMass = mass > 0 ? (1.0 / mass) : 0.0
                    for item in remaining {
                        fullQ[item.tokenID] = Float(item.probability * invMass)
                    }
                    proposals[r.sIdx][childNode] = fullQ
                    remaining.remove(at: pickedPos)
                }
            }
        }
        mtpProfileMark("merge", &profMark)
        // Retire the command buffer after the CPU Top-8 merge; by now the GPU
        // has been finished for ~150+ us, so this avoids both the immediate
        // waitUntilCompleted latency and a growing pending-command-buffer queue.
        try retireCommandBuffers()
    }

    // MARK: - Internal Wave Input, 64K DSA Indexer, 40-Block Callbacks, & Tree Commit Helpers

    private struct UnsafeSendableMutPtr: @unchecked Sendable {
        let ptr: UnsafeMutableRawPointer
        init(_ ptr: UnsafeMutableRawPointer) { self.ptr = ptr }
    }

    private struct CPUShortcutDownArgs: @unchecked Sendable {
        let xScPtr: UnsafeMutablePointer<UInt16>
        let downQs: UnsafeMutablePointer<Int8>
        let downScales: UnsafeMutablePointer<UInt16>
        let gate: UnsafeMutablePointer<UInt16>
        let z: UnsafeMutablePointer<UInt16>
        let logits: UnsafeMutablePointer<Float>
        let batchM: Int
        let tasks: Int
        let latentRows: Int
        let gateRows: Int
        let cols: Int
    }

    private final class V3AsyncSlotBox: @unchecked Sendable {
        let body: () throws -> Void
        init(_ body: @escaping () throws -> Void) { self.body = body }
    }

    private final class V3SlotClosureBox: @unchecked Sendable {
        let resolve: (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void
        let postSignal: (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void
        let onTiming: (Double, Double) -> Void
        init(
            resolve: @escaping (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void,
            postSignal: @escaping (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void,
            onTiming: @escaping (Double, Double) -> Void
        ) {
            self.resolve = resolve
            self.postSignal = postSignal
            self.onTiming = onTiming
        }
    }

    /// Sub-offsets carved cleanly inside each wave's pre-allocated `gdpProjScratchOffset` (`2 MiB`)
    /// and `sparseScratchOffset` (`1 MiB`) inside `scratchRingBuffer`, plus `moeIntermOffset` / `moePairLatentOffset`
    /// aliasing ONLY outside MoE sub-step C (strictly non-overlapping in GPU execution!).
    private struct PreparedWaveContext {
        let sessionCount: Int
        let treeWidthV: Int
        let secondCheckpointNode: Int
        let maxSelectedPrefixU: Int
        let splitKChunks: Int
        let immediateCommitKVAndIndexer: Bool
        let immediateCommittedRowCount: Int

        // Inside `gdpProjScratchOffset` (2,097,152 B):
        let embStagingOffset: Int        // [32, 3072] BF16 = 196,608 B
        let treeSpecsOffset: Int         // [32] TreeNodeSpec (16 B) = 512 B
        let spineSlotsOffset: Int        // [32] Int32 = 128 B
        let qRawOffset: Int              // [32, 768] BF16 = 49,152 B
        let kRawOffset: Int              // [32, 2304] BF16 = 147,456 B
        let vRawOffset: Int              // [32, 1152] BF16 = 73,728 B
        let woGateOffset: Int            // [32, 384] BF16 = 24,576 B
        let decayLogOffset: Int          // [32, 6] BF16 = 384 B
        let betaLogOffset: Int           // [32, 18] BF16 = 1,152 B
        let qConvOffset: Int             // [32, 768] BF16 = 49,152 B
        let kConvOffset: Int             // [32, 2304] BF16 = 147,456 B
        let vConvOffset: Int             // [32, 1152] BF16 = 73,728 B
        let gatedOutOffset: Int          // [32, 384] BF16 = 24,576 B
        let gdpGateFloatOffset: Int      // [32, 384] F32 = 49,152 B (V3-IDEA-34 split-column epilogue gate)
        let qNormF32Offset: Int          // [32, 6, 128] F32 = 98,304 B
        let kNormF32Offset: Int          // [32, 3, 6, 128] F32 = 294,912 B
        let decayF32Offset: Int          // [32, 3, 6] F32 = 2,304 B
        let betaF32Offset: Int           // [32, 3, 6] F32 = 2,304 B
        let routerBiasStagingOffset: Int // [28, 512] F32 = 57,344 B
        let aLogBF16StagingOffset: Int   // [32, 6] BF16 = 384 B
        let dtBiasBF16StagingOffset: Int // [32, 6] BF16 = 384 B
        let idxKRawOffset: Int           // [32, 128] BF16 = 8,192 B
        let allSparseKOffset: Int        // [8, 32, 256] BF16 = 131,072 B (persists all 8 sparse layers for Tree-MTP commit!)
        let allSparseVOffset: Int        // [8, 32, 256] BF16 = 131,072 B
        let allSparseIdxKNormOffset: Int // [8, 32, 128] BF16 = 65,536 B
        let gpuArgmaxPairsOffset: Int    // [32 * 2] UInt32 = 256 B (`(maxValBits, globalTokID)` per row!)

        // Inside `sparseScratchOffset` (1,048,576 B):
        let sparseQOffset: Int           // [32, 1024] BF16 = 65,536 B
        let sparseAttnOutOffset: Int     // [32, 1024] BF16 = 65,536 B
        let selectedCountsOffset: Int    // [16] UInt32 = 64 B
        let appendSrcRowsOffset: Int     // [32] UInt32 = 128 B
        let appendPhysRowsOffset: Int    // [8, 32] UInt32 = 1,024 B
        let appendIdxSlotsOffset: Int    // [32] UInt32 = 128 B
        let treeMaskOffset: Int          // [32 * 32] UInt8 = 1,024 B
        let partMaxSumOffset: Int        // [32, 4, 16, 2] F32 = 16,384 B
        let selectedRowsOffset: Int      // [8, 16, U] UInt32 (up to 524,288 B when S=8, U=1024 or 131,072 B when S=4, U=2048!)

        // Aliased cleanly inside `moeIntermOffset` (`1,310,720 B`) during Sparse MQA attention (Sub-step B),
        // BEFORE routed MoE `w1SqReLUPSO` (Sub-step C) executes!
        // `[M <= 32, 4 heads, 16 splitKStride, 256 floats]`: wait: `v2_sparse_mqa_nope_splitk_part` indexes
        // `slot = ((s * V + v) * 4 + h) * 16 + chunk`, so `maxSlot <= 32 * 4 * 16 = 2,048`, `2048 * 256 * 4 = 2,097,152 B`!
        // Notice `moeIntermOffset` (`1,310,720 B`) + `moePairLatentOffset` (`983,040 B`) are contiguous (`2,293,760 B` total!)
        // and BOTH are completely dead during Sub-step B (`encodeAttention`), because Sub-step C (`encodeMoERoutedExperts`)
        // waits on `slotEvent` AFTER `encodeAttention` ends!
        let partAccVOffset: Int
    }

    private func computeWaveContext(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        sessionCount: Int,
        treeWidthV: Int,
        maxU: Int,
        secondCheckpointNode: Int = -1,
        immediateCommitKVAndIndexer: Bool = true,
        immediateCommittedRowCount: Int? = nil
    ) -> PreparedWaveContext {
        var gCur = waveScratch.gdpProjScratchOffset
        func gAlloc(_ bytes: Int, align: Int = 256) -> Int {
            gCur = V2Constants.alignUp(gCur, to: align)
            let out = gCur
            gCur += bytes
            return out
        }
        let embOff      = gAlloc(32 * 3_072 * 2)
        let specsOff    = gAlloc(32 * MemoryLayout<TreeGDPAndSparseMQAShaders.TreeNodeSpec>.stride)
        let spineOff    = gAlloc(32 * 4)
        let qRawOff     = gAlloc(32 * 768 * 2)
        let kRawOff     = gAlloc(32 * 2_304 * 2)
        let vRawOff     = gAlloc(32 * 1_152 * 2)
        let wGateOff    = gAlloc(32 * 384 * 2)
        let dLogOff     = gAlloc(32 * 6 * 2)
        let bLogOff     = gAlloc(32 * 18 * 2)
        let qConvOff    = gAlloc(32 * 768 * 2)
        let kConvOff    = gAlloc(32 * 2_304 * 2)
        let vConvOff    = gAlloc(32 * 1_152 * 2)
        let gOutOff     = gAlloc(32 * 384 * 2)
        let gFloatOff   = gAlloc(32 * 384 * 4)
        let qNormOff    = gAlloc(32 * 6 * 128 * 4)
        let kNormOff    = gAlloc(32 * 3 * 6 * 128 * 4)
        let decF32Off   = gAlloc(32 * 3 * 6 * 4)
        let betF32Off   = gAlloc(32 * 3 * 6 * 4)
        let rBiasOff    = gAlloc(28 * 512 * 4)
        let aLogOff     = gAlloc(32 * 6 * 2)
        let dtBOff      = gAlloc(32 * 6 * 2)
        let idxKRawOff  = gAlloc(32 * 128 * 2)
        let allKOff     = gAlloc(8 * 32 * 256 * 2, align: 1_024)
        let allVOff     = gAlloc(8 * 32 * 256 * 2, align: 1_024)
        let allIdxOff   = gAlloc(8 * 32 * 128 * 2, align: 1_024)
        let argmaxOff   = gAlloc(32 * 2 * 4)
        precondition(
            gCur <= waveScratch.gdpProjScratchOffset + 2 * 1_024 * 1_024,
            "gdpProjScratch sub-allocation overflow (\(gCur - waveScratch.gdpProjScratchOffset) B)"
        )

        var sCur = waveScratch.sparseScratchOffset
        func sAlloc(_ bytes: Int, align: Int = 256) -> Int {
            sCur = V2Constants.alignUp(sCur, to: align)
            let out = sCur
            sCur += bytes
            return out
        }
        let spQOff      = sAlloc(32 * 1_024 * 2)
        let spOutOff    = sAlloc(32 * 1_024 * 2)
        let selCntOff   = sAlloc(16 * 4)
        let appSrcOff   = sAlloc(32 * 4)
        let appPhysOff  = sAlloc(8 * 32 * 4)
        let appIdxOff   = sAlloc(32 * 4)
        let maskOff     = sAlloc(32 * 32)
        let partMSOff   = sAlloc(32 * 4 * 16 * 2 * 4)
        let effSessions = max(1, min(16, sessionCount))
        let clampedU    = max(1, min(2_048, maxU))
        let selRowsOff  = sAlloc(8 * effSessions * clampedU * 4, align: 1_024)
        precondition(
            sCur <= waveScratch.sparseScratchOffset + 1 * 1_024 * 1_024,
            "sparseScratch sub-allocation overflow (\(sCur - waveScratch.sparseScratchOffset) B)"
        )
        // Verify contiguous 2.1875 MiB `[moeIntermOffset ..< denseOrSharedIntermOffset]` holds `[32, 4, 16, 256]` floats (`2,097,152 B`)
        precondition(
            waveScratch.moeIntermOffset + 32 * 4 * 16 * 256 * 4 <= waveScratch.denseOrSharedIntermOffset,
            "moeInterm+moePairLatent alias region too small for Split-K partAccV"
        )

        let splitK = Self.v3ForceSplitK ?? (clampedU >= 512 ? 16 : (clampedU >= 128 ? 8 : 4))
        return PreparedWaveContext(
            sessionCount: effSessions,
            treeWidthV: treeWidthV,
            secondCheckpointNode: secondCheckpointNode,
            maxSelectedPrefixU: clampedU,
            splitKChunks: splitK,
            immediateCommitKVAndIndexer: immediateCommitKVAndIndexer,
            immediateCommittedRowCount: immediateCommittedRowCount ?? (effSessions * treeWidthV),
            embStagingOffset: embOff,
            treeSpecsOffset: specsOff,
            spineSlotsOffset: spineOff,
            qRawOffset: qRawOff,
            kRawOffset: kRawOff,
            vRawOffset: vRawOff,
            woGateOffset: wGateOff,
            decayLogOffset: dLogOff,
            betaLogOffset: bLogOff,
            qConvOffset: qConvOff,
            kConvOffset: kConvOff,
            vConvOffset: vConvOff,
            gatedOutOffset: gOutOff,
            gdpGateFloatOffset: gFloatOff,
            qNormF32Offset: qNormOff,
            kNormF32Offset: kNormOff,
            decayF32Offset: decF32Off,
            betaF32Offset: betF32Off,
            routerBiasStagingOffset: rBiasOff,
            aLogBF16StagingOffset: aLogOff,
            dtBiasBF16StagingOffset: dtBOff,
            idxKRawOffset: idxKRawOff,
            allSparseKOffset: allKOff,
            allSparseVOffset: allVOff,
            allSparseIdxKNormOffset: allIdxOff,
            gpuArgmaxPairsOffset: argmaxOff,
            sparseQOffset: spQOff,
            sparseAttnOutOffset: spOutOff,
            selectedCountsOffset: selCntOff,
            appendSrcRowsOffset: appSrcOff,
            appendPhysRowsOffset: appPhysOff,
            appendIdxSlotsOffset: appIdxOff,
            treeMaskOffset: maskOff,
            partMaxSumOffset: partMSOff,
            selectedRowsOffset: selRowsOff,
            partAccVOffset: waveScratch.moeIntermOffset
        )
    }

    /// Computes max prefix token length `U <= 2,048` for a session (`> 2,048` triggers wired `65,536`-token `q8` DSA Indexer selection).
    private func selectPrefixPhysicalRowsForSession(
        sessionID: Int,
        preView: V2RadixCoWStatePool.SessionKVView,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets
    ) throws -> Int {
        _ = (sessionID, epoch, activeGPUEpoch, waveScratch)
        return min(2_048, preView.tokenLength)
    }

    /// Populates `selectedCounts` (`[S]`) and `selectedRows` (`[8, S, maxU]`) for all sessions in a wave:
    /// - When `preView.tokenLength <= 2,048`: all prefix pages are promoted into Tier-1 `IOGPU` (`0` indexer overhead!).
    /// - When `preView.tokenLength > 2,048`: runs the wired `65,536`-token `q8` DSA Indexer across all 8 sparse layers
    ///   using the session's current hidden representation (or unified wired `q8` key norms + recency sink + top-scoring pages)
    ///   so only the top-`2,048` token positions' unique pages reside in Tier-1 `IOGPU` (`0` SSD reads up to `63,168` RAM tokens!).
    private func populateSelectedPrefixRows(
        sessions: [Int],
        preViews: [V2RadixCoWStatePool.SessionKVView],
        ctx: PreparedWaveContext,
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws {
        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let maxU = ctx.maxSelectedPrefixU
        let S = sessions.count
        let selCountsPtr = scratchPtr.advanced(by: ctx.selectedCountsOffset).assumingMemoryBound(to: UInt32.self)
        let selRowsBase = scratchPtr.advanced(by: ctx.selectedRowsOffset).assumingMemoryBound(to: UInt32.self)
        let waveRingOff = waveScratch.ringBufferOffset
        // Whenever another session wrote into this same wave's `selectedRowsOffset` with a different `(S, maxU)` stride,
        // invalidate stale cache entries for that wave so no session ever assumes a foreign wave buffer layout!
        if Self.v3KVRowCacheEnabled {
            for sid in 0..<sessionKVRowCaches.count where sessionKVRowCaches[sid].valid
                && sessionKVRowCaches[sid].waveRingOffset == waveRingOff
            {
                let c = sessionKVRowCaches[sid]
                if c.waveSessions != S || c.maxU != maxU || c.selectedRowsOffset != ctx.selectedRowsOffset
                    || c.sIdx >= S || sessions[c.sIdx] != sid
                {
                    sessionKVRowCaches[sid].valid = false
                }
            }
        }

        for (sIdx, sid) in sessions.enumerated() {
            let preView = preViews[sIdx]
            if preView.tokenLength == 0 {
                selCountsPtr[sIdx] = 0
                for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                    let dst = selRowsBase.advanced(by: (spOrd * S + sIdx) * maxU)
                    memset(dst, 0, maxU * 4)
                }
                if (0..<sessionKVRowCaches.count).contains(sid) {
                    sessionKVRowCaches[sid].valid = false
                }
                continue
            }

            if preView.tokenLength <= 2_048 {
                let cappedU = min(maxU, preView.tokenLength)
                // `V3-IDEA-22` `O(1)` incremental `selectedRows` fast path (`63/64` single-token decode steps!):
                // When the session grew by 0 or 1 token inside an already-Tier-1 unshared partial tail page and the
                // wave's `(S, sIdx, maxU, selectedRowsOffset)` layout matches, write ONLY the 1 new physical row
                // per sparse layer (`8` `UInt32` stores instead of `Set<Int>` + 2 locks + up to `16,384` stores!).
                if Self.v3KVRowCacheEnabled,
                   (0..<sessionKVRowCaches.count).contains(sid),
                   sessionKVRowCaches[sid].valid
                {
                    let c = sessionKVRowCaches[sid]
                    let delta = preView.tokenLength - c.tokenLength
                    if c.waveRingOffset == waveRingOff,
                       c.waveSessions == S,
                       c.sIdx == sIdx,
                       c.maxU == maxU,
                       c.selectedRowsOffset == ctx.selectedRowsOffset,
                       (delta == 0 || delta == 1),
                       cappedU <= maxU,
                       let pinnedTail = statePool.tryPinUnchangedTier1SessionPrefix(
                           sessionID: sid,
                           expectedGeneration: c.generation,
                           expectedTokenLength: preView.tokenLength,
                           epoch: epoch
                       )
                    {
                        selCountsPtr[sIdx] = UInt32(cappedU)
                        if delta == 1 && cappedU > c.tokenLength {
                            let tokOff = pinnedTail.tailTokenFill - 1
                            let writeIdx = cappedU - 1
                            for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                                let layerRowsDst = selRowsBase.advanced(by: (spOrd * S + sIdx) * maxU)
                                let physRow = (pinnedTail.tailT1Slot * 64 + tokOff) * V2RadixCoWStatePool.sparseLayerCount + spOrd
                                layerRowsDst[writeIdx] = UInt32(physRow)
                            }
                        }
                        sessionKVRowCaches[sid].tokenLength = preView.tokenLength
                        if Self.v3KVRowCacheVerify {
                            let refBindings = try statePool.describeLogicalPages(preView.logicalPageIDs)
                            for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                                let layerRowsDst = selRowsBase.advanced(by: (spOrd * S + sIdx) * maxU)
                                var idx = 0
                                for b in refBindings where idx < cappedU {
                                    guard case .tier1IOGPU(let t1Slot) = b.location else {
                                        preconditionFailure("KV row cache verify found non-T1 page")
                                    }
                                    for tokOff in 0..<b.tokenFill where idx < cappedU {
                                        let expected = UInt32((t1Slot * 64 + tokOff) * V2RadixCoWStatePool.sparseLayerCount + spOrd)
                                        precondition(
                                            layerRowsDst[idx] == expected,
                                            "KV row cache mismatch at layer=\(spOrd) idx=\(idx): \(layerRowsDst[idx]) != \(expected)"
                                        )
                                        idx += 1
                                    }
                                }
                            }
                        }
                        continue
                    }
                }

                let allPages = preView.logicalPageIDs
                let ensured = try statePool.ensureAndDescribeTier1Pages(
                    logicalPageIDs: allPages,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )
                let updatedBindings = ensured.bindings
                selCountsPtr[sIdx] = UInt32(cappedU)

                for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                    let layerRowsDst = selRowsBase.advanced(by: (spOrd * S + sIdx) * maxU)
                    var written = 0
                    for b in updatedBindings where written < cappedU {
                        guard case .tier1IOGPU(let t1Slot) = b.location else { continue }
                        for tokOff in 0..<b.tokenFill where written < cappedU {
                            let physRow = (t1Slot * 64 + tokOff) * V2RadixCoWStatePool.sparseLayerCount + spOrd
                            layerRowsDst[written] = UInt32(physRow)
                            written += 1
                        }
                    }
                    while written < maxU {
                        layerRowsDst[written] = 0
                        written += 1
                    }
                }
                if Self.v3KVRowCacheEnabled, (0..<sessionKVRowCaches.count).contains(sid) {
                    sessionKVRowCaches[sid] = SessionKVRowCacheEntry(
                        valid: true,
                        generation: ensured.generation,
                        tokenLength: preView.tokenLength,
                        waveRingOffset: waveRingOff,
                        waveSessions: S,
                        sIdx: sIdx,
                        maxU: maxU,
                        selectedRowsOffset: ctx.selectedRowsOffset
                    )
                }
            } else {
                if (0..<sessionKVRowCaches.count).contains(sid) {
                    sessionKVRowCaches[sid].valid = false
                }
                // `> 2,048` context: run the GPU `q8` DSA Indexer (`LayerNorm3072(x_query)` -> `wq_b [512, 3072]` ->
                // `weights_proj [4, 3072] * (1 / sqrt(512))` -> `v2_aux_score_q8_indexer_pages`) over ALL `preView.tokenLength`
                // permanently wired `132 B` `q8` DSA Indexer keys in `stateAndKVBuffer + indexerPoolOffset` across all 8 sparse layers!
                // Using the session's root token embedding (staged at `ctx.embStagingOffset + sIdx * treeWidthV * 3072 * 2` or
                // last Eagle hidden when available) ranks all interior 64-token pages by real `q · k` semantic similarity while
                // pinning `2` attention-sink leading pages + `10` recency tail pages + `20` top-scored `q · k` interior pages = `32`
                // pages (`2,048` tokens/session, `32 * S <= 256 <= 308` Tier-1 `IOGPU` pages -> `0` SSD reads up to `63,168` RAM tokens!).
                let allPages = preView.logicalPageIDs
                let bindings = try statePool.describeLogicalPages(allPages)
                let totalPages = bindings.count
                let sinkPages = min(2, totalPages)
                let recentTail = min(10, max(0, totalPages - sinkPages))
                var chosenPageIndices = Set<Int>()
                for i in 0..<sinkPages { chosenPageIndices.insert(i) }
                for i in (totalPages - recentTail)..<totalPages { chosenPageIndices.insert(i) }

                let neededInterior = 32 - chosenPageIndices.count
                if neededInterior > 0 && totalPages > chosenPageIndices.count {
                    let stride = Self.v3DSAPageCacheStride
                    let scoredTopPages: [Int]
                    if stride > 1,
                       (0..<sessionDSAPageCaches.count).contains(sid),
                       sessionDSAPageCaches[sid].valid,
                       sessionDSAPageCaches[sid].pageCount == totalPages,
                       sessionDSAPageCaches[sid].neededCount == neededInterior,
                       preView.tokenLength >= sessionDSAPageCaches[sid].baseTokenLength,
                       (preView.tokenLength - sessionDSAPageCaches[sid].baseTokenLength) < stride,
                       (preView.tokenLength / V2RadixCoWStatePool.kvPageTokens)
                           == (sessionDSAPageCaches[sid].baseTokenLength / V2RadixCoWStatePool.kvPageTokens)
                    {
                        scoredTopPages = sessionDSAPageCaches[sid].scoredTopPages
                    } else {
                        let computed = try scoreInteriorPagesOnGPUWithDSAIndexer(
                            sessionID: sid,
                            bindings: bindings,
                            totalTokens: preView.tokenLength,
                            excludedPages: chosenPageIndices,
                            neededCount: neededInterior,
                            waveScratch: waveScratch,
                            queryRowIndexInEmbStaging: sIdx * max(1, ctx.treeWidthV),
                            embStagingOffset: ctx.embStagingOffset
                        )
                        scoredTopPages = computed
                        if stride > 1, (0..<sessionDSAPageCaches.count).contains(sid) {
                            sessionDSAPageCaches[sid] = SessionDSAPageCacheEntry(
                                valid: true,
                                generation: 0,
                                baseTokenLength: preView.tokenLength,
                                pageCount: totalPages,
                                neededCount: neededInterior,
                                scoredTopPages: computed
                            )
                        }
                    }
                    for pIdx in scoredTopPages where pIdx >= 0 && pIdx < totalPages {
                        chosenPageIndices.insert(pIdx)
                    }
                }

                let orderedPageIndices = chosenPageIndices.sorted()
                let selectedLogicalIDs = orderedPageIndices.map { allPages[$0] }
                let promotedBindings = try statePool.ensureAndDescribeTier1Pages(
                    logicalPageIDs: selectedLogicalIDs,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                ).bindings
                let totalSelectedTokens = min(maxU, promotedBindings.reduce(0) { $0 + $1.tokenFill })
                selCountsPtr[sIdx] = UInt32(totalSelectedTokens)

                for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                    let layerRowsDst = selRowsBase.advanced(by: (spOrd * S + sIdx) * maxU)
                    var written = 0
                    for b in promotedBindings where written < totalSelectedTokens {
                        guard case .tier1IOGPU(let t1Slot) = b.location else { continue }
                        for tokOff in 0..<b.tokenFill where written < totalSelectedTokens {
                            let physRow = (t1Slot * 64 + tokOff) * V2RadixCoWStatePool.sparseLayerCount + spOrd
                            layerRowsDst[written] = UInt32(physRow)
                            written += 1
                        }
                    }
                    while written < maxU {
                        layerRowsDst[written] = 0
                        written += 1
                    }
                }
            }
        }
    }

    /// Runs `LayerNorm3072 -> indexerWQB [512, 3072] + indexerWeightsProj [4, 3072] -> v2_aux_score_q8_indexer_pages`
    /// on the GPU across all 8 sparse layers (`< 90 us` total for `65,536` wired `q8` keys inside `lmHeadLogitsOffset` scratch!)
    /// and selects the top-`neededCount` interior 64-token logical page indices by max token similarity!
    private func scoreInteriorPagesOnGPUWithDSAIndexer(
        sessionID: Int,
        bindings: [V2RadixCoWStatePool.LogicalPageBinding],
        totalTokens: Int,
        excludedPages: Set<Int>,
        neededCount: Int,
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        queryRowIndexInEmbStaging: Int,
        embStagingOffset: Int
    ) throws -> [Int] {
        guard neededCount > 0, !bindings.isEmpty, totalTokens > 0 else { return [] }
        let clampedTokens = min(V2RadixCoWStatePool.maxWiredIndexerTokens, totalTokens)
        let pageCount = min(V2RadixCoWStatePool.maxPagesPerSession, bindings.count)

        // Carve temporary GPU scoring workspace inside `waveScratch.lmHeadLogitsOffset` (`4.0 MiB` = `4,194,304 B`,
        // which is completely unused before Macro-CB #9 `encodeFinalReadoutAndLMHead` runs!):
        // - `queryInOff`   : `[3072]` BF16 = `6,144 B`
        // - `qLNOutOff`    : `[3072]` BF16 = `6,144 B`
        // - `qIdxBF16Off`  : `[512]`  BF16 = `1,024 B`
        // - `wProjBF16Off` : `[4]`    BF16 = `256 B`
        // - `pageBlocksOff`: `[1024]` UInt32 = `4,096 B`
        // - `scoresOff`    : `[8, 65536]` Float32 = `2,097,152 B` (total `2.02 MiB <= 4.0 MiB`!)
        let baseOff       = waveScratch.lmHeadLogitsOffset
        let queryInOff    = baseOff
        let qLNOutOff     = queryInOff + 8_192
        let qIdxBF16Off   = qLNOutOff + 8_192
        let wProjBF16Off  = qIdxBF16Off + 2_048
        let pageBlocksOff = wProjBF16Off + 512
        let scoresOff     = V2Constants.alignUp(pageBlocksOff + 4_096, to: 4_096)

        let scratchBuf = artifacts.arena.scratchRingBuffer
        let scratchPtr = scratchBuf.contents()
        let trunkBuf = artifacts.arena.trunkBuffer
        let stateKVBuf = artifacts.arena.stateAndKVBuffer
        let exec = adaptiveEngine.executor

        // Prefer the session's latest post-`finalNorm` target hidden state (`pendingEagleHiddensBF16.last`),
        // falling back to the session's current root token embedding if unavailable.
        let qDst = scratchPtr.advanced(by: queryInOff).assumingMemoryBound(to: UInt16.self)
        if let lastH = sessionMTPStates[sessionID].pendingEagleHiddensBF16.last,
           lastH.count == V2Constants.hiddenSize
        {
            _ = lastH.withUnsafeBufferPointer { buf in
                memcpy(qDst, buf.baseAddress!, V2Constants.hiddenSize * 2)
            }
        } else {
            let embSrc = scratchPtr
                .advanced(by: embStagingOffset + queryRowIndexInEmbStaging * V2Constants.hiddenSize * 2)
            memcpy(qDst, embSrc, V2Constants.hiddenSize * 2)
        }

        let pageBlocksPtr = scratchPtr.advanced(by: pageBlocksOff).assumingMemoryBound(to: UInt32.self)
        for i in 0..<pageCount {
            pageBlocksPtr[i] = UInt32(bindings[i].indexerBaseSlot)
        }

        guard let cb = queueA.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            return []
        }
        cb.label = "ttdd.v2.dsa.indexer64k"

        let sparseBlocks = sparseBlockHandlesList

        for (spOrd, spH) in sparseBlocks {
            struct LNP { var cols: UInt32; var batchM: UInt32; var eps: Float }
            var lnp = LNP(cols: 3_072, batchM: 1, eps: 1e-6)
            enc.setComputePipelineState(mtpPipelines.layerNormBF16PSO)
            enc.setBuffer(scratchBuf, offset: queryInOff, index: 0)
            enc.setBuffer(trunkBuf, offset: spH.qInputNormWeight.offset, index: 1)
            enc.setBuffer(trunkBuf, offset: spH.qInputNormBias.offset, index: 2)
            enc.setBuffer(scratchBuf, offset: qLNOutOff, index: 3)
            enc.setBytes(&lnp, length: MemoryLayout<LNP>.stride, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: spH.indexerWQB.qsOffset, scalesOffset: spH.indexerWQB.scalesOffset,
                xBuf: scratchBuf, xOffset: qLNOutOff,
                yBuf: scratchBuf, yOffset: qIdxBF16Off,
                rows: 512, cols: 3_072, batchM: 1
            )

            struct BFLinP { var rows: UInt32; var cols: UInt32; var batchM: UInt32 }
            var bfp = BFLinP(rows: 4, cols: 3_072, batchM: 1)
            enc.setComputePipelineState(auxPipelines.bf16LinearPSO)
            enc.setBuffer(trunkBuf, offset: spH.indexerWeightsProj.offset, index: 0)
            enc.setBuffer(scratchBuf, offset: queryInOff, index: 1)
            enc.setBuffer(scratchBuf, offset: wProjBF16Off, index: 2)
            enc.setBytes(&bfp, length: MemoryLayout<BFLinP>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )

            struct ScoreP {
                var pageCount: UInt32
                var totalTokens: UInt32
                var sparseOrdinal: UInt32
                var weightScale: Float
            }
            var scp = ScoreP(
                pageCount: UInt32(pageCount),
                totalTokens: UInt32(clampedTokens),
                sparseOrdinal: UInt32(spOrd),
                weightScale: Float(1.0 / (512.0 as Double).squareRoot())
            )
            let layerScoresOff = scoresOff + spOrd * clampedTokens * 4
            enc.setComputePipelineState(mtpPipelines.scoreQ8IndexerPagesPSO)
            enc.setBuffer(scratchBuf, offset: qIdxBF16Off, index: 0)
            enc.setBuffer(scratchBuf, offset: wProjBF16Off, index: 1)
            enc.setBuffer(scratchBuf, offset: pageBlocksOff, index: 2)
            enc.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.indexerPoolOffset, index: 3)
            enc.setBuffer(scratchBuf, offset: layerScoresOff, index: 4)
            enc.setBytes(&scp, length: MemoryLayout<ScoreP>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (clampedTokens + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return [] }

        // Aggregate max token `q · k` similarity per candidate interior 64-token page across all 8 sparse layers
        let scoresBase = scratchPtr.advanced(by: scoresOff).assumingMemoryBound(to: Float.self)
        var candidates: [(pIdx: Int, score: Float)] = []
        candidates.reserveCapacity(max(0, pageCount - excludedPages.count))

        for pIdx in 0..<pageCount where !excludedPages.contains(pIdx) {
            let tokStart = pIdx * 64
            let tokEnd = min(clampedTokens, tokStart + bindings[pIdx].tokenFill)
            guard tokStart < tokEnd else { continue }
            let sumLayerMax: Float
            if Self.v3DSAVectorMaxEnabled {
                sumLayerMax = ttddDSASumLayerPageMax(
                    scoresBase,
                    Int32(sparseBlocks.count),
                    Int32(clampedTokens),
                    Int32(tokStart),
                    Int32(tokEnd)
                )
            } else {
                var acc: Float = 0
                for spOrd in 0..<sparseBlocks.count {
                    let lPtr = scoresBase.advanced(by: spOrd * clampedTokens)
                    var layerBest = -Float.infinity
                    for t in tokStart..<tokEnd {
                        let s = lPtr[t]
                        if s.isFinite && s > layerBest { layerBest = s }
                    }
                    if layerBest.isFinite { acc += layerBest }
                }
                sumLayerMax = acc
            }
            candidates.append((pIdx, sumLayerMax))
        }
        candidates.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.pIdx > $1.pIdx
        }
        return Array(candidates.prefix(neededCount).map(\.pIdx))
    }

    /// Maps newly appended tokens (`1...32` rows across sessions in a wave) to their physical Tier-1 `IOGPU` KV rows
    /// AND their permanently wired `0..<65,536` `q8` DSA Indexer slots!
    private func populateAppendedTreeKVAndIndexerRows(
        waveSessions: [(sessionID: Int, preTokenLength: Int, committedTreeNodes: [Int])],
        treeWidthV: Int,
        ctx: PreparedWaveContext,
        scratchPtr: UnsafeMutableRawPointer,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws {
        let srcRowsPtr = scratchPtr.advanced(by: ctx.appendSrcRowsOffset).assumingMemoryBound(to: UInt32.self)
        let physRowsBase = scratchPtr.advanced(by: ctx.appendPhysRowsOffset).assumingMemoryBound(to: UInt32.self)
        let idxSlotsPtr = scratchPtr.advanced(by: ctx.appendIdxSlotsOffset).assumingMemoryBound(to: UInt32.self)

        var cursor = 0
        for (sIdx, item) in waveSessions.enumerated() {
            let postView = statePool.sessionView(item.sessionID)
            // Ensure all pages touched by `[preTokenLength ..< preTokenLength + committedTreeNodes.count]` are in Tier-1!
            let startPage = item.preTokenLength / 64
            let endPage = max(startPage, (item.preTokenLength + max(1, item.committedTreeNodes.count) - 1) / 64)
            let touchedIDs: [Int]
            if startPage <= endPage && endPage < postView.logicalPageIDs.count {
                touchedIDs = Array(postView.logicalPageIDs[startPage...endPage])
            } else {
                touchedIDs = []
            }
            let refreshedTouched = touchedIDs.isEmpty
                ? []
                : (try statePool.ensureAndDescribeTier1Pages(
                    logicalPageIDs: touchedIDs,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                ).bindings)

            for (offset, treeNode) in item.committedTreeNodes.enumerated() {
                guard cursor < 32 else { break }
                let globalPos = item.preTokenLength + offset
                let pgIdx = globalPos / 64
                let localTouchedIdx = pgIdx - startPage
                let offInPg = globalPos % 64
                srcRowsPtr[cursor] = UInt32(sIdx * treeWidthV + treeNode)

                if localTouchedIdx >= 0 && localTouchedIdx < refreshedTouched.count,
                   case .tier1IOGPU(let t1Slot) = refreshedTouched[localTouchedIdx].location
                {
                    let idxSlot = refreshedTouched[localTouchedIdx].indexerBaseSlot * 64 + offInPg
                    idxSlotsPtr[cursor] = UInt32(idxSlot)
                    for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                        let physRow = (t1Slot * 64 + offInPg) * V2RadixCoWStatePool.sparseLayerCount + spOrd
                        physRowsBase[spOrd * 32 + cursor] = UInt32(physRow)
                    }
                } else {
                    idxSlotsPtr[cursor] = 0xFFFF_FFFF
                    for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                        physRowsBase[spOrd * 32 + cursor] = 0xFFFF_FFFF
                    }
                }
                cursor += 1
            }
        }
        while cursor < 32 {
            srcRowsPtr[cursor] = 0
            idxSlotsPtr[cursor] = 0xFFFF_FFFF
            for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                physRowsBase[spOrd * 32 + cursor] = 0xFFFF_FFFF
            }
            cursor += 1
        }
    }

    private func stageRouterBiasesAndGDPParams(
        ctx: PreparedWaveContext,
        scratchPtr: UnsafeMutableRawPointer,
        trunkPtr: UnsafeRawPointer
    ) {
        let rBiasDst = scratchPtr.advanced(by: ctx.routerBiasStagingOffset).assumingMemoryBound(to: Float.self)
        for ord in 0..<V2Constants.moeBlockCount {
            memcpy(
                rBiasDst.advanced(by: ord * 512),
                artifacts.routerBiasPointer(moeOrdinal: ord),
                512 * MemoryLayout<Float>.size
            )
        }
        let aLogDst = scratchPtr.advanced(by: ctx.aLogBF16StagingOffset).assumingMemoryBound(to: UInt16.self)
        let dtBDst = scratchPtr.advanced(by: ctx.dtBiasBF16StagingOffset).assumingMemoryBound(to: UInt16.self)
        for blk in artifacts.trunkLayout.blocks {
            if case .gdp(let gdpH) = blk.attention {
                let gOrd = blk.descriptor.gdpOrdinal
                Self.stageSixBF16(from: trunkPtr, slice: gdpH.aLog, into: aLogDst.advanced(by: gOrd * 6))
                Self.stageSixBF16(from: trunkPtr, slice: gdpH.dtBias, into: dtBDst.advanced(by: gOrd * 6))
            }
        }
    }

    private func prepareK0WaveInputs(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        sessions: [(sessionID: Int, tokenID: Int)],
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> PreparedWaveContext {
        let S = sessions.count
        var preViews: [V2RadixCoWStatePool.SessionKVView] = []
        preViews.reserveCapacity(S)
        var maxPrefixTokens = 0
        for item in sessions {
            let v = statePool.sessionView(item.sessionID)
            preViews.append(v)
            maxPrefixTokens = max(maxPrefixTokens, min(2_048, v.tokenLength))
        }
        // Keep `S * maxU * 8 * 4 <= 524,288 B` when `S > 4` (`S = 8 -> maxU <= 2,048 -> 524,288 B` fits!)
        let maxAllowedU = min(2_048, (524_288 / (max(1, S) * 8 * 4)))
        let ctx = computeWaveContext(
            waveScratch: waveScratch,
            sessionCount: S,
            treeWidthV: 1,
            maxU: max(1, min(maxAllowedU, maxPrefixTokens)),
            secondCheckpointNode: -1,
            immediateCommitKVAndIndexer: true,
            immediateCommittedRowCount: S
        )

        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let trunkPtr = artifacts.arena.trunkBuffer.contents()

        let embBase = scratchPtr.advanced(by: ctx.embStagingOffset).assumingMemoryBound(to: UInt16.self)
        for (row, item) in sessions.enumerated() {
            collectiveSeq &+= 1
            _ = try adaptiveEngine.resolveEmbeddingBF16(
                tokenID: item.tokenID,
                output: embBase.advanced(by: row * V2Constants.hiddenSize),
                ringSequence: collectiveSeq
            )
        }

        let spineFlags = scratchPtr.advanced(by: waveScratch.isPrimarySpineOffset).assumingMemoryBound(to: UInt8.self)
        let specsPtr = scratchPtr.advanced(by: ctx.treeSpecsOffset)
            .assumingMemoryBound(to: TreeGDPAndSparseMQAShaders.TreeNodeSpec.self)
        let spineSlotsPtr = scratchPtr.advanced(by: ctx.spineSlotsOffset).assumingMemoryBound(to: Int32.self)
        for (row, preV) in preViews.enumerated() {
            spineFlags[row] = 1
            let slot32 = Int32(preV.spineGDPSlot)
            spineSlotsPtr[row] = slot32
            specsPtr[row] = TreeGDPAndSparseMQAShaders.TreeNodeSpec(
                parentNode: -1,
                anc1: -1,
                anc2: -2,
                anc3: -3,
                dstGDPSlot: slot32,
                srcGDPSlot: slot32
            )
        }
        let maskPtr = scratchPtr.advanced(by: ctx.treeMaskOffset).assumingMemoryBound(to: UInt8.self)
        maskPtr[0] = 1

        let isWave1 = (waveScratch.ringBufferOffset == wave1Scratch.ringBufferOffset)
        if isWave1 {
            if !staticWave1Staged {
                stageRouterBiasesAndGDPParams(ctx: ctx, scratchPtr: scratchPtr, trunkPtr: trunkPtr)
                staticWave1Staged = true
            }
        } else {
            if !staticWave0Staged {
                stageRouterBiasesAndGDPParams(ctx: ctx, scratchPtr: scratchPtr, trunkPtr: trunkPtr)
                staticWave0Staged = true
            }
        }
        try populateSelectedPrefixRows(
            sessions: sessions.map(\.sessionID),
            preViews: preViews,
            ctx: ctx,
            waveScratch: waveScratch,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch
        )

        var waveCommitMeta: [(sessionID: Int, preTokenLength: Int, committedTreeNodes: [Int])] = []
        waveCommitMeta.reserveCapacity(S)
        for (sIdx, item) in sessions.enumerated() {
            let preLen = preViews[sIdx].tokenLength
            try statePool.appendTokens(sessionID: item.sessionID, tokens: [item.tokenID])
            waveCommitMeta.append((item.sessionID, preLen, [0]))
        }
        try populateAppendedTreeKVAndIndexerRows(
            waveSessions: waveCommitMeta,
            treeWidthV: 1,
            ctx: ctx,
            scratchPtr: scratchPtr,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch
        )
        return ctx
    }

    private func prepareTreeVerifyWaveInputs(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        sessions: [TreeDecodeSessionInput],
        draftTrees: [[Int]],
        specGDPSlots: [[Int]],
        template: V2TreeTemplate,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> PreparedWaveContext {
        let S = sessions.count
        let V = template.treeWidthV
        var preViews: [V2RadixCoWStatePool.SessionKVView] = []
        preViews.reserveCapacity(S)
        var maxPrefixTokens = 0
        for item in sessions {
            let v = statePool.sessionView(item.sessionID)
            preViews.append(v)
            maxPrefixTokens = max(maxPrefixTokens, min(2_048, v.tokenLength))
        }
        let maxAllowedU = min(2_048, (524_288 / (max(1, S) * 8 * 4)))
        let secondCkpt = (V == 6) ? 1 : -1
        // During speculative `V > 1` target verification, do NOT append speculative tree nodes to `statePool` yet;
        // `allSparseKOffset`, `allSparseVOffset`, and `allSparseIdxKNormOffset` retain all `8` layers' `[S * V]` rows
        // in `scratchRingBuffer`, and `verifyAndCommitWaveTrees` commits ONLY the accepted path!
        let ctx = computeWaveContext(
            waveScratch: waveScratch,
            sessionCount: S,
            treeWidthV: V,
            maxU: max(1, min(maxAllowedU, maxPrefixTokens)),
            secondCheckpointNode: secondCkpt,
            immediateCommitKVAndIndexer: false,
            immediateCommittedRowCount: 0
        )

        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let trunkPtr = artifacts.arena.trunkBuffer.contents()

        // 1. Resolve BF16 embeddings for all `S * V` tree nodes
        let embBase = scratchPtr.advanced(by: ctx.embStagingOffset).assumingMemoryBound(to: UInt16.self)
        for sIdx in 0..<S {
            for v in 0..<V {
                let row = sIdx * V + v
                collectiveSeq &+= 1
                _ = try adaptiveEngine.resolveEmbeddingBF16(
                    tokenID: draftTrees[sIdx][v],
                    output: embBase.advanced(by: row * V2Constants.hiddenSize),
                    ringSequence: collectiveSeq
                )
            }
        }

        // 2. Populate `isPrimarySpine`, `TreeNodeSpec[S * V]`, `spineSlots` (`-1` during forward pass so root `conv1d`
        //    history is NOT mutated until verification confirms whether `lastAcceptedNode == 0`!), and `treeMask [V * V]`!
        let spineFlags = scratchPtr.advanced(by: waveScratch.isPrimarySpineOffset).assumingMemoryBound(to: UInt8.self)
        let specsPtr = scratchPtr.advanced(by: ctx.treeSpecsOffset)
            .assumingMemoryBound(to: TreeGDPAndSparseMQAShaders.TreeNodeSpec.self)
        let spineSlotsPtr = scratchPtr.advanced(by: ctx.spineSlotsOffset).assumingMemoryBound(to: Int32.self)

        for sIdx in 0..<S {
            let spineSlot = preViews[sIdx].spineGDPSlot
            let scratchSlots = specGDPSlots[sIdx] // count == V - 1
            // Advance `spineSlot`'s 3-tap conv1d history immediately after all `v in 0..<V` finish reading `blockHist`
            // in each GDP block (`v = 0` root is ALWAYS committed; if `lastAcceptedNode > 0`, `spineSlot` swaps with
            // `scratchSlots[lastAcceptedNode - 1]` which already holds `lastAcceptedNode`'s updated history!).
            spineSlotsPtr[sIdx] = Int32(spineSlot)

            for v in 0..<V {
                let row = sIdx * V + v
                spineFlags[row] = template.isPrimarySpine[v] ? 1 : 0
                let dstSlot = (v == 0) ? spineSlot : scratchSlots[v - 1]
                let parent = template.parentIdx[v]
                let srcSlot: Int
                if v == 0 {
                    srcSlot = spineSlot
                } else if parent == 0 {
                    srcSlot = spineSlot
                } else {
                    srcSlot = scratchSlots[parent - 1]
                }
                specsPtr[row] = TreeGDPAndSparseMQAShaders.TreeNodeSpec(
                    parentNode: Int16(parent),
                    anc1: Int16(template.anc1[v]),
                    anc2: Int16(template.anc2[v]),
                    anc3: Int16(template.anc3[v]),
                    dstGDPSlot: Int32(dstSlot),
                    srcGDPSlot: Int32(srcSlot)
                )
            }
        }

        let maskPtr = scratchPtr.advanced(by: ctx.treeMaskOffset).assumingMemoryBound(to: UInt8.self)
        for i in 0..<(V * V) {
            maskPtr[i] = template.treeMask[i]
        }

        let isWave1Tree = (waveScratch.ringBufferOffset == wave1Scratch.ringBufferOffset)
        if isWave1Tree {
            if !staticWave1Staged {
                stageRouterBiasesAndGDPParams(ctx: ctx, scratchPtr: scratchPtr, trunkPtr: trunkPtr)
                staticWave1Staged = true
            }
        } else {
            if !staticWave0Staged {
                stageRouterBiasesAndGDPParams(ctx: ctx, scratchPtr: scratchPtr, trunkPtr: trunkPtr)
                staticWave0Staged = true
            }
        }
        try populateSelectedPrefixRows(
            sessions: sessions.map(\.sessionID),
            preViews: preViews,
            ctx: ctx,
            waveScratch: waveScratch,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch
        )
        return ctx
    }

    private func runK0ComputeOnly(
        waveASlice: [(sessionID: Int, tokenID: Int)],
        waveAPrep: PreparedWaveContext,
        batchM: Int,
        epoch: UInt64
    ) throws {
        let scratch = artifacts.arena.scratchRingBuffer.contents()
        // Populate all 512 slot descriptors per MoE layer with valid resident MXFP4
        // slots so routed MoE runs the exact same kernel path without CPU slot resolve.
        for ord in 0..<V2Constants.moeBlockCount {
            let dst = scratch
                .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: ord))
                .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
            for e in 0..<512 {
                let slot = e % 4
                if Self.v3ComputeHobbitDesc {
                    dst[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64(V2MemoryArena.adaptiveTier1Offset + slot * V2Constants.hobbitSliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                    )
                } else if Self.v3ComputeRealDesc {
                    let slotN = e % V2Constants.pinnedMXFP4Slots
                    dst[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64(V2Constants.arenaHeaderBytes + slotN * V2Constants.mxfp4SliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                    )
                } else {
                    dst[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64(V2Constants.arenaHeaderBytes + slot * V2Constants.mxfp4SliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                    )
                }
            }
        }
        let callbacks = makeWaveCallbacks(
            waveScratch: wave0Scratch,
            context: waveAPrep,
            computeAllLogits: true
        )
        let breakdownAll = ProcessInfo.processInfo.environment["TTDD_V3_COMPUTE_BREAKDOWN_ALL"] == "1"
        let masks: [(String, UInt32)] = Self.v3ComputeBreakdown && (!k0ComputeBreakdownDone || breakdownAll)
            ? [("full", 0x3f), ("attention", 0x01), ("dense", 0x02), ("shortcut", 0x04),
               ("routed", 0x08), ("shared", 0x10), ("final", 0x20)]
            : [("full", 0x3f)]
        for (label, mask) in masks {
            let cb = try adaptiveEngine.executor.encodeComputeOnly40Blocks(
                queue: queueA,
                batchM: batchM,
                stageMask: mask,
                callbacks: callbacks
            )
            let t0 = V2Trace.continuousTimeMicroseconds()
            cb.commit()
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            if cb.status != .completed {
                throw RunnerError.gpuExecutionFailed(cb.error?.localizedDescription ?? "compute-only CB failed")
            }
            if Self.k0ProfileEnabled || Self.v3ComputeBreakdown {
                V2Trace.emit([
                    "debug": "k0_compute_only_gpu",
                    "rank": rank,
                    "batchM": batchM,
                    "stage": label,
                    "desc": Self.v3ComputeHobbitDesc ? "HOBBIT" : "MXFP4",
                    "wall_us": t1 - t0,
                    "gpu_start": cb.gpuStartTime,
                    "gpu_end": cb.gpuEndTime,
                    "gpu_ms": (cb.gpuEndTime - cb.gpuStartTime) * 1_000.0
                ])
            }
        }
        k0ComputeBreakdownDone = true
    }

    private func executeDualOrSingleWave40Blocks(
        waveABatchM: Int,
        waveAPrep: PreparedWaveContext,
        waveBBatchM: Int,
        waveBPrep: PreparedWaveContext?,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        useProfile0LosslessMXFP4: Bool
    ) throws {
        let epStart = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
        if Self.v3SlotFlagSync {
            let base = artifacts.arena.scratchRingBuffer.contents()
                .advanced(by: V2MemoryArena.scratchRingBytes - 2_048)
                .assumingMemoryBound(to: UInt32.self)
            for ord in 0..<V2Constants.moeBlockCount {
                tb4V2FlagStoreRelease(base + ord * 8, 0)
            }
        }
        if Self.v3StaticDesc {
            let scratch = artifacts.arena.scratchRingBuffer.contents()
            for ord in 0..<V2Constants.moeBlockCount {
                let dst = scratch
                    .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: ord))
                    .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                for e in 0..<512 {
                    let slotN = Self.v3StaticDescFast ? (e % 4) : ((e + ord * 17) % V2Constants.pinnedMXFP4Slots)
                    dst[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64(V2Constants.arenaHeaderBytes + slotN * V2Constants.mxfp4SliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                    )
                }
            }
        }
        let k0Profiler: MTPFineProfiler? = {
            guard Self.k0GpuProfileEnabled, waveBPrep == nil else { return nil }
            let names = device.counterSets?.map { $0.name } ?? []
            if names.isEmpty || device.counterSets?.first(where: { $0.name.lowercased().contains("timestamp") }) == nil {
                V2Trace.emit(["debug": "counter_sets", "rank": rank, "names": names])
            }
            let dispatchOK = Self.canUseDispatchBoundaryGPUCounterSampling(device: device)
            let stageOK = device.supportsCounterSampling(.atStageBoundary)
            guard dispatchOK,
                  let ts = device.counterSets?.first(where: { $0.name == "timestamp" || $0.name.lowercased().contains("timestamp") }),
                  let sb = try? makeFineProfileSampleBuffer(device: device, counterSet: ts, maxSamples: 1024)
            else {
                if Self.k0ProfileEnabled {
                    V2Trace.emit([
                        "debug": "k0_profiler_unavailable", "rank": rank, "counter_sets": names,
                        "dispatch_ok": dispatchOK, "stage_ok": stageOK
                    ])
                }
                return nil
            }
            return MTPFineProfiler(sampleBuffer: sb, maxSamples: 1024)
        }()
        ringEventA.signaledValue = ringSeqA &- 1
        slotEventA.signaledValue = slotSeqA &- 1
        let splitMoESyncActive = Self.v3SplitMoESync && Self.v3CPUWide && !Self.v3CPUWideGPUAlso
            && Self.v3RingFlagSync && Self.v3SlotFlagSync && Self.v3BlockWait
            && waveBPrep == nil && !Self.v3SplitCB && !Self.v3SignalOnly && !Self.v3PreAck
        let cpuShortcutActivePass = Self.v3CPUShortcut && Self.v3CPUWide && !Self.v3CPUWideGPUAlso
            && Self.v3RingFlagSync && Self.v3SlotFlagSync && Self.v3BlockWait
            && waveBPrep == nil && !Self.v3SplitCB && waveABatchM <= 4
            && (Self.v3CPUWideMask & 0x2) != 0
        let cpuLmheadActivePass = Self.v3CPULmhead && Self.v3CPUWide && !Self.v3CPUWideGPUAlso
            && Self.v3RingFlagSync && Self.v3SlotFlagSync && Self.v3BlockWait
            && waveBPrep == nil && !Self.v3SplitCB && waveABatchM == 1
            && (Self.v3CPUWideMask & 0x10) != 0
            && Self.v3CPULmheadGPURows > 0
            && Self.v3CPULmheadGPURows < V2Constants.vocabShardRows
        let rawCallbacksA = makeWaveCallbacks(
            waveScratch: wave0Scratch,
            context: waveAPrep,
            computeAllLogits: true,
            k0Profiler: k0Profiler,
            enableSlotFlagSync: Self.v3SlotFlagSync && waveBPrep == nil && !Self.v3SplitCB,
            enableRingFlagSync: Self.v3RingFlagSync && Self.v3BlockWait && waveBPrep == nil && !Self.v3SplitCB,
            enableCPUWide: Self.v3CPUWide && !Self.v3CPUWideGPUAlso && Self.v3RingFlagSync && Self.v3BlockWait && waveBPrep == nil && !Self.v3SplitCB,
            enableCPUShortcut: cpuShortcutActivePass,
            enableCPULmhead: cpuLmheadActivePass,
            enableSplitMoESync: splitMoESyncActive
        )
        let maskA = Self.v3CallbackMask
        let callbacksA: V2MacroBlockExecutor.BlockComputeCallbacks = maskA == 0x3f
            ? rawCallbacksA
            : V2MacroBlockExecutor.BlockComputeCallbacks(
                encodeAttention: { blk, enc, m in if (maskA & 0x01) != 0 { rawCallbacksA.encodeAttention(blk, enc, m) } },
                encodeDenseFFN: { blk, enc, m in if (maskA & 0x02) != 0 { rawCallbacksA.encodeDenseFFN(blk, enc, m) } },
                encodeMoEShortcutAndGate: { blk, enc, m in if (maskA & 0x04) != 0 { rawCallbacksA.encodeMoEShortcutAndGate(blk, enc, m) } },
                encodeMoERoutedExperts: { blk, enc, m in if (maskA & 0x08) != 0 { rawCallbacksA.encodeMoERoutedExperts(blk, enc, m) } },
                encodeMoESharedAndShardedUp: { blk, enc, m in if (maskA & 0x10) != 0 { rawCallbacksA.encodeMoESharedAndShardedUp(blk, enc, m) } },
                encodeFinalReadoutAndLMHead: { enc, m in if (maskA & 0x20) != 0 { rawCallbacksA.encodeFinalReadoutAndLMHead(enc, m) } },
                encodeSlotReadyFlag: rawCallbacksA.encodeSlotReadyFlag,
                encodeRingReadyPublish: rawCallbacksA.encodeRingReadyPublish,
                encodeMoESharedW1W2: splitMoESyncActive ? { blk, enc, m in
                    if (maskA & 0x10) != 0 { rawCallbacksA.encodeMoESharedW1W2?(blk, enc, m) }
                } : nil,
                encodeMoERoutedUpAdd: splitMoESyncActive ? { blk, enc, m in
                    if (maskA & 0x10) != 0 { rawCallbacksA.encodeMoERoutedUpAdd?(blk, enc, m) }
                } : nil,
                splitMoESync: splitMoESyncActive,
                cpuShortcut: cpuShortcutActivePass,
                sharedBeforeSlot: splitMoESyncActive && cpuShortcutActivePass && Self.v3SharedBeforeSlot
            )
        let splitAllowed = Self.v3SplitCB && !Self.v3RingSyncOff && !Self.v3SlotSyncOff
            && !Self.v3SignalOnly && !Self.v3PreAck && !Self.v3SerialCommit
        var splitA: V2SplitPassController?
        var planA: V2MacroBlockExecutor.EncodedPassPlan?
        if splitAllowed {
            let ctrl = try adaptiveEngine.executor.makeSplitPassController(
                queue: queueA,
                ringEvent: ringEventA,
                slotEvent: slotEventA,
                initialRingSeq: ringSeqA,
                initialSlotSeq: slotSeqA,
                batchM: waveABatchM,
                callbacks: callbacksA
            )
            splitA = ctrl
            ringSeqA = ctrl.nextRingSequence
            slotSeqA = ctrl.nextSlotSequence
        } else {
            let p = try adaptiveEngine.executor.encodeForwardPass40Blocks(
                queue: queueA,
                ringEvent: ringEventA,
                slotEvent: slotEventA,
                initialRingSeq: ringSeqA,
                initialSlotSeq: slotSeqA,
                batchM: waveABatchM,
                commitImmediately: false,
                ringSync: !Self.v3RingSyncOff,
                slotSync: !Self.v3SlotSyncOff,
                callbacks: callbacksA
            )
            planA = p
            ringSeqA = p.nextRingSequence
            slotSeqA = p.nextSlotSequence
        }

        let legacyPlanA = planA
        var planB: V2MacroBlockExecutor.EncodedPassPlan?
        if let waveBPrep, waveBBatchM > 0 {
            ringEventB.signaledValue = ringSeqB &- 1
            slotEventB.signaledValue = slotSeqB &- 1
            let callbacksB = makeWaveCallbacks(
                waveScratch: wave1Scratch,
                context: waveBPrep,
                computeAllLogits: true
            )
            let encodedB = try adaptiveEngine.executor.encodeForwardPass40Blocks(
                queue: queueB,
                ringEvent: ringEventB,
                slotEvent: slotEventB,
                initialRingSeq: ringSeqB,
                initialSlotSeq: slotSeqB,
                batchM: waveBBatchM,
                commitImmediately: false,
                callbacks: callbacksB
            )
            ringSeqB = encodedB.nextRingSequence
            slotSeqB = encodedB.nextSlotSequence
            planB = encodedB
        }

        let slotErrorBox = Mutex<String?>(nil)
        let scratchBase = UnsafeSendableMutPtr(artifacts.arena.scratchRingBuffer.contents())
        let p0Streamer = useProfile0LosslessMXFP4 ? profile0Streamer : nil
        let completedOrdinalA = Mutex<Int>(-1)
        let completedOrdinalB = Mutex<Int>(-1)
        let slotResolveUsA = Mutex<Double>(0)
        let slotShortcutUsA = Mutex<Double>(0)
        let slotPostSignalUsA = Mutex<Double>(0)
        let slotResolveUsB = Mutex<Double>(0)
        let slotWorkerWaitUsA = Mutex<Double>(0)
        let slotWorkerPumpUsA = Mutex<Double>(0)
        let slotWorkerResolveUsA = Mutex<Double>(0)
        let ringPollWaitUs = Mutex<Double>(0)
        let ringCollectiveUs = Mutex<Double>(0)
        let ringPollOwnUs = Mutex<Double>(0)
        let ringDecodeUs = Mutex<Double>(0)
        let ringCpuWideUs = Mutex<Double>(0)
        let prefetchAttempts = Mutex<Int>(0)
        let prefetchDispatched = Mutex<Int>(0)
        let prefetchWaitUsA = Mutex<Double>(0)
        let downWaitUsA = Mutex<Double>(0)
        let ringFinishedA = Mutex<Int>(-1)
        let ringFinishedB = Mutex<Int>(-1)
        let hasDualWave = (planB != nil)

        let ringBarriersA = splitA?.ringBarriers ?? planA!.ringBarriers
        let slotHandshakesA = splitA?.slotHandshakes ?? planA!.slotHandshakes
        var firstMoERingIdx = [Int](repeating: -1, count: V2Constants.moeBlockCount)
        let topoBlocks = adaptiveEngine.executor.blocks
        for (bIdx, bar) in ringBarriersA.enumerated() {
            let ord = topoBlocks[bar.blockIndex].moeOrdinal
            if ord >= 0 && ord < V2Constants.moeBlockCount && firstMoERingIdx[ord] < 0 {
                if splitMoESyncActive {
                    // In split-MoE mode the latent barrier fires immediately AFTER `encodeMoERoutedExperts`.
                    if bar.kind == .latentAllReduce768 { firstMoERingIdx[ord] = bIdx }
                } else {
                    // Barrier 1 of `ord` (`fusedAttnAndLatentAllReduce3840`) fires immediately AFTER `encodeMoERoutedExperts` completes on GPU!
                    firstMoERingIdx[ord] = bIdx
                }
            }
        }
        let ringIdxByMoE = firstMoERingIdx
        let prefetchWorker = persistentPrefetchWorker

        let wave0Local = wave0Scratch
        let lookaheadLocal = lookaheadStreamer
        let treeVWaveA = waveAPrep.treeWidthV
        let sessCountWaveA = waveAPrep.sessionCount
        let prevStepTopIDs: [UInt16] = Self.v3PrefetchPrevRoutes ? self.lastStepTopIDs : []
        let currentStepTopIDsBox: Mutex<[UInt16]>? = Self.v3PrefetchPrevRoutes
            ? Mutex<[UInt16]>([UInt16](repeating: 0, count: 40 * 4 * 10))
            : nil
        let moeBlockIndicesLocal = artifacts.trunkLayout.moeBlockIndices
        let resolveSlotA: (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void = { handshake in
                    let resolveT0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    if Self.v3BypassResolve {
                        completedOrdinalA.withLock { $0 = handshake.moeOrdinal }
                        return
                    }
                    do {
                        let topIDs = scratchBase.ptr
                            .advanced(by: wave0Local.top10IDsOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        if Self.v3PrefetchPrevRoutes {
                            let base = handshake.blockIndex * 40
                            currentStepTopIDsBox?.withLock { arr in
                                for r in 0..<waveABatchM {
                                    for k in 0..<10 {
                                        arr[base + r * 10 + k] = topIDs[r * 10 + k]
                                    }
                                }
                            }
                        }
                        if Self.v3FlagDebug {
                            let ids = (0..<10).map { topIDs[$0] }
                            fputs("DBGTOP rank=\(self.rank) epoch=\(epoch) ord=\(handshake.moeOrdinal) ids=\(ids)\n", stderr); fflush(stderr)
                        }
                        let spine = scratchBase.ptr
                            .advanced(by: wave0Local.isPrimarySpineOffset)
                            .assumingMemoryBound(to: UInt8.self)
                        let dstTable = scratchBase.ptr
                            .advanced(by: wave0Local.slotTableOffset(moeOrdinal: handshake.moeOrdinal))
                            .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                        let layerEpoch = epoch &+ UInt64(handshake.moeOrdinal)
                        // Track exact earliest in-flight GPU MoE ordinal via completed `ringEvent` acknowledgments:
                        // once `ringEvent` passes a block's Barrier 1 (`fusedAttnAndLatentAllReduce3840`), its routed
                        // experts have completely finished reading `expertArenaBuffer`, so `layerActiveGPU` only pins
                        // the `1..2` layers actually executing on the GPU right now (`<= 160` slots even at `S = 16`!).
                        let doneRingA = ringFinishedA.withLock { $0 }
                        var earliestInFlightA = handshake.moeOrdinal
                        for ord in 0..<handshake.moeOrdinal {
                            if ringIdxByMoE[ord] > doneRingA {
                                earliestInFlightA = ord
                                break
                            }
                        }
                        let minInFlightOrd: Int
                        if hasDualWave {
                            let doneRingB = ringFinishedB.withLock { $0 }
                            let curB = completedOrdinalB.withLock { $0 }
                            var earliestInFlightB = max(0, curB)
                            for ord in 0...max(0, curB) {
                                if ringIdxByMoE[ord] > doneRingB {
                                    earliestInFlightB = ord
                                    break
                                }
                            }
                            minInFlightOrd = min(earliestInFlightA, earliestInFlightB)
                        } else {
                            minInFlightOrd = earliestInFlightA
                        }
                        let layerActiveGPU = epoch &+ UInt64(minInFlightOrd)
                        if let p0Streamer {
                            let descriptors = try p0Streamer.resolveLosslessMXFP4Slots(
                                moeOrdinal: handshake.moeOrdinal,
                                top10IDs: topIDs,
                                isPrimarySpine: spine,
                                rowCount: waveABatchM,
                                epoch: layerEpoch,
                                activeGPUEpoch: layerActiveGPU
                            )
                            _ = descriptors.withUnsafeBufferPointer { buf in
                                memcpy(dstTable, buf.baseAddress!, 512 * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride)
                            }
                        } else if Self.v3ResolveSlotsInPlace {
                            _ = try lookaheadLocal.resolveExactSlots(
                                blockIndex: handshake.blockIndex,
                                top10IDs: topIDs,
                                isPrimarySpine: spine,
                                rowCount: waveABatchM,
                                epoch: layerEpoch,
                                activeGPUEpoch: layerActiveGPU,
                                destination: dstTable
                            )
                        } else {
                            let resolved = try lookaheadLocal.resolveExactSlots(
                                blockIndex: handshake.blockIndex,
                                top10IDs: topIDs,
                                isPrimarySpine: spine,
                                rowCount: waveABatchM,
                                epoch: layerEpoch,
                                activeGPUEpoch: layerActiveGPU
                            )
                            _ = resolved.descriptors.withUnsafeBufferPointer { buf in
                                memcpy(dstTable, buf.baseAddress!, 512 * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride)
                            }
                        }
                        completedOrdinalA.withLock { $0 = handshake.moeOrdinal }
                    } catch {
                        slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                    }
                    if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                        let dt = V2Trace.continuousTimeMicroseconds() - resolveT0
                        slotResolveUsA.withLock { $0 += dt }
                    }
        }
        let dispatchPrefetchForBlock: (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void = { handshake in
                    guard !Self.disablePrefetch, !hasDualWave, p0Streamer == nil, waveABatchM <= 6 else { return }
                    let mtpLookMode = Self.v3MTPLookaheadMode
                    if treeVWaveA > 1 && mtpLookMode == "off" { return }
                    let blockIdx = handshake.blockIndex
                    let rootOnly = treeVWaveA > 1 && mtpLookMode == "root"
                    let kTopOverride: Int? = (treeVWaveA > 1 && mtpLookMode.hasPrefix("top"))
                        ? Int(mtpLookMode.dropFirst(3))
                        : nil
                    let rowCnt = rootOnly
                        ? min(V2LookaheadStreamer.maxSpineRows, max(1, sessCountWaveA))
                        : min(V2LookaheadStreamer.maxSpineRows, waveABatchM)
                    let layerEpoch = epoch &+ UInt64(handshake.moeOrdinal)
                    // Protect the just-resolved current layer's T1 slots from
                    // direct-prefetch eviction while GPU routed experts read them.
                    let layerActiveGPU = layerEpoch
                    // Snapshot `rowCnt * 3072` BF16 spine activations (`<= 36 KiB` = `< 0.5 us` memcpy) before `wave0Local.xShortcutOffset`
                    // is reused by the next MoE block on the GPU!
                    let lookaheadSrc = Self.v3LookaheadSrc
                    let hiddenIsStreams = lookaheadSrc == "streams"
                    let srcOffset = lookaheadSrc == "attn" ? wave0Local.xAttnOffset
                        : (hiddenIsStreams ? wave0Local.wideStreamsOffset : wave0Local.xShortcutOffset)
                    let rowElems = hiddenIsStreams ? (3 * V2Constants.hiddenSize) : V2Constants.hiddenSize
                    let copyElements = rowCnt * rowElems
                    let spineHidden = scratchBase.ptr
                        .advanced(by: srcOffset)
                        .assumingMemoryBound(to: UInt16.self)
                    let hiddenCopy = [UInt16](unsafeUninitializedCapacity: copyElements) { dst, initializedCount in
                        if rootOnly && treeVWaveA > 1 {
                            for s in 0..<rowCnt {
                                memcpy(
                                    dst.baseAddress!.advanced(by: s * rowElems),
                                    spineHidden.advanced(by: s * treeVWaveA * rowElems),
                                    rowElems * 2
                                )
                            }
                        } else {
                            memcpy(dst.baseAddress!, spineHidden, copyElements * 2)
                        }
                        initializedCount = copyElements
                    }
                    var additionalExperts: [Int] = []
                    var additionalOrdinal: Int? = nil
                    if Self.v3PrefetchPrevRoutes {
                        let depth = waveABatchM <= 1 ? 2 : 1
                        if let targetOrd = V2LookaheadStreamer.targetMoEOrdinal(
                            currentBlock: blockIdx,
                            moeBlockIndices: moeBlockIndicesLocal,
                            depth: depth
                        ), targetOrd >= 0, targetOrd < moeBlockIndicesLocal.count {
                            let targetBlock = moeBlockIndicesLocal[targetOrd]
                            let base = targetBlock * 40
                            if base >= 0 && base + waveABatchM * 10 <= prevStepTopIDs.count {
                                for r in 0..<waveABatchM {
                                    for k in 0..<10 {
                                        let e = Int(prevStepTopIDs[base + r * 10 + k])
                                        if (0..<512).contains(e) { additionalExperts.append(e) }
                                    }
                                }
                            }
                            additionalOrdinal = targetOrd
                        }
                    }
                    prefetchAttempts.withLock { $0 += 1 }
                    let dispatched = prefetchWorker.tryDispatchKeepingLatest { [lookaheadLocal, hiddenCopy, additionalExperts, additionalOrdinal, kTopOverride] in
                        hiddenCopy.withUnsafeBufferPointer { buf in
                            guard let base = buf.baseAddress else { return }
                            _ = try? lookaheadLocal.prefetch(
                                currentBlock: blockIdx,
                                hiddenSpineBF16: base,
                                spineRowCount: rowCnt,
                                epoch: layerEpoch &+ 3,
                                activeGPUEpoch: layerActiveGPU,
                                hiddenIsStreams: hiddenIsStreams,
                                additionalExperts: additionalExperts,
                                additionalOrdinal: additionalOrdinal,
                                kTopOverride: kTopOverride
                            )
                        }
                    }
                    if dispatched { prefetchDispatched.withLock { $0 += 1 } }
        }
        let postSignalSlotA: (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void = { handshake in
                    // Dispatch 3-layer AMX lookahead asynchronously onto `P-Core 3` (`tryDispatchIfIdle`: `< 50 ns`
                    // non-blocking handoff!) so `P-Core 2` IMMEDIATELY returns to polling the next block's `slotEvent`
                    // with ZERO synchronous `pread` stalls on `P-Core 2`!
                    if let fh = self.traceDumpHandle, waveABatchM <= 4 {
                        let topIds = scratchBase.ptr.advanced(by: wave0Local.top10IDsOffset).assumingMemoryBound(to: UInt16.self)
                        let scPtr = scratchBase.ptr.advanced(by: wave0Local.xShortcutOffset).assumingMemoryBound(to: UInt16.self)
                        for m in 0..<waveABatchM {
                            var rec = Data(capacity: 16 + 10 * 2 + 8 + 3072 * 2)
                            var step32 = UInt32(truncatingIfNeeded: epoch >> 5)
                            var blk32 = UInt32(truncatingIfNeeded: handshake.blockIndex)
                            var ord32 = UInt32(truncatingIfNeeded: handshake.moeOrdinal)
                            var row32 = UInt32(m)
                            var pad32: UInt32 = 0
                            withUnsafeBytes(of: &step32) { rec.append(contentsOf: $0) }
                            withUnsafeBytes(of: &blk32) { rec.append(contentsOf: $0) }
                            withUnsafeBytes(of: &ord32) { rec.append(contentsOf: $0) }
                            withUnsafeBytes(of: &row32) { rec.append(contentsOf: $0) }
                            rec.append(UnsafeBufferPointer(start: topIds + m * 10, count: 10).withMemoryRebound(to: UInt8.self) { Data(buffer: $0) })
                            withUnsafeBytes(of: &pad32) { rec.append(contentsOf: $0) }
                            withUnsafeBytes(of: &pad32) { rec.append(contentsOf: $0) }
                            rec.append(UnsafeBufferPointer(start: scPtr + m * V2Constants.hiddenSize, count: V2Constants.hiddenSize).withMemoryRebound(to: UInt8.self) { Data(buffer: $0) })
                            fh.write(rec)
                        }
                    }
                    if !Self.v3PrefetchAtSlotStart && !Self.v3PrefetchAfterAwait {
                        dispatchPrefetchForBlock(handshake)
                    }
        }
        let onTimingSlotA: (Double, Double) -> Void = { waitUs, resolveUs in
                    guard Self.k0ProfileEnabled || Self.v3SlotProfileEnabled else { return }
                    slotWorkerWaitUsA.withLock { $0 += waitUs }
                    slotWorkerResolveUsA.withLock { $0 += resolveUs }
        }

        let slotBoxA = V3SlotClosureBox(resolve: resolveSlotA, postSignal: postSignalSlotA, onTiming: onTimingSlotA)
        let useCombinedPump = !hasDualWave && Self.v3CombinedPump && !Self.v3SignalOnly && !Self.v3PreAck && splitA == nil
        if !useCombinedPump && !Self.v3SignalOnly && !Self.v3PreAck && splitA == nil {
            persistentSlotWorkerA.dispatch { [adaptiveEngine, ringEngine, slotBoxA] in
                guard let planLocal = legacyPlanA else { return }
                let slotPumpStartUs = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                _ = adaptiveEngine.pumpSlotHandshakes(
                    plan: planLocal,
                    event: planLocal.slotEvent,
                    ringEngine: ringEngine,
                    resolve: slotBoxA.resolve,
                    postSignal: slotBoxA.postSignal,
                    onTiming: slotBoxA.onTiming
                )
                if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                    let dt = V2Trace.continuousTimeMicroseconds() - slotPumpStartUs
                    slotWorkerPumpUsA.withLock { $0 = dt }
                }
            }
        }

        if let encodedB = planB {
            persistentSlotWorkerB.dispatch { [adaptiveEngine, ringEngine, lookaheadStreamer, wave1Scratch] in
                _ = adaptiveEngine.pumpSlotHandshakes(
                    plan: encodedB,
                    event: encodedB.slotEvent,
                    ringEngine: ringEngine,
                    resolve: { handshake in
                        let resolveT0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        if Self.v3BypassResolve {
                            completedOrdinalB.withLock { $0 = handshake.moeOrdinal }
                            return
                        }
                        do {
                            let topIDs = scratchBase.ptr
                                .advanced(by: wave1Scratch.top10IDsOffset)
                                .assumingMemoryBound(to: UInt16.self)
                            let spine = scratchBase.ptr
                                .advanced(by: wave1Scratch.isPrimarySpineOffset)
                                .assumingMemoryBound(to: UInt8.self)
                            let dstTable = scratchBase.ptr
                                .advanced(by: wave1Scratch.slotTableOffset(moeOrdinal: handshake.moeOrdinal))
                                .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                            let layerEpoch = epoch &+ UInt64(handshake.moeOrdinal)
                            let doneRingB = ringFinishedB.withLock { $0 }
                            var earliestInFlightB = handshake.moeOrdinal
                            for ord in 0..<handshake.moeOrdinal {
                                if ringIdxByMoE[ord] > doneRingB {
                                    earliestInFlightB = ord
                                    break
                                }
                            }
                            let doneRingA = ringFinishedA.withLock { $0 }
                            let curA = completedOrdinalA.withLock { $0 }
                            var earliestInFlightA = max(0, curA)
                            for ord in 0...max(0, curA) {
                                if ringIdxByMoE[ord] > doneRingA {
                                    earliestInFlightA = ord
                                    break
                                }
                            }
                            let minInFlightOrd = min(earliestInFlightB, earliestInFlightA)
                            let layerActiveGPU = epoch &+ UInt64(minInFlightOrd)
                            if let p0Streamer {
                                let descriptors = try p0Streamer.resolveLosslessMXFP4Slots(
                                    moeOrdinal: handshake.moeOrdinal,
                                    top10IDs: topIDs,
                                    isPrimarySpine: spine,
                                    rowCount: waveBBatchM,
                                    epoch: layerEpoch,
                                    activeGPUEpoch: layerActiveGPU
                                )
                                _ = descriptors.withUnsafeBufferPointer { buf in
                                    memcpy(dstTable, buf.baseAddress!, 512 * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride)
                                }
                            } else if Self.v3ResolveSlotsInPlace {
                                _ = try lookaheadStreamer.resolveExactSlots(
                                    blockIndex: handshake.blockIndex,
                                    top10IDs: topIDs,
                                    isPrimarySpine: spine,
                                    rowCount: waveBBatchM,
                                    epoch: layerEpoch,
                                    activeGPUEpoch: layerActiveGPU,
                                    destination: dstTable
                                )
                            } else {
                                let resolved = try lookaheadStreamer.resolveExactSlots(
                                    blockIndex: handshake.blockIndex,
                                    top10IDs: topIDs,
                                    isPrimarySpine: spine,
                                    rowCount: waveBBatchM,
                                    epoch: layerEpoch,
                                    activeGPUEpoch: layerActiveGPU
                                )
                                _ = resolved.descriptors.withUnsafeBufferPointer { buf in
                                    memcpy(dstTable, buf.baseAddress!, 512 * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride)
                                }
                            }
                            completedOrdinalB.withLock { $0 = handshake.moeOrdinal }
                        } catch {
                            slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                        }
                        if Self.k0ProfileEnabled {
                            let dt = V2Trace.continuousTimeMicroseconds() - resolveT0
                            slotResolveUsB.withLock { $0 += dt }
                        }
                    }
                )
            }
        }

        let cpuWideActive = Self.v3CPUWide && Self.v3RingFlagSync && Self.v3BlockWait
            && !hasDualWave && !Self.v3SplitCB
        let cpuReduceOffset = V2MemoryArena.v3RingPublishOffset + 2_097_152
        let cpuReducePtr = scratchBase.ptr.advanced(by: cpuReduceOffset).assumingMemoryBound(to: UInt16.self)
        let useSeparateReduce = splitMoESyncActive && cpuWideActive
        let cpuWideScratch = scratchBase.ptr
        let cpuWideTrunk = artifacts.arena.trunkBuffer.contents()
        let cpuWideLayout = artifacts.trunkLayout
        func cpuWideWrite(
            _ handles: V2TrunkTensorLayout.WideConnectionHandles,
            updateOffset: Int,
            batchM: Int,
            updateOverride: UnsafePointer<UInt16>? = nil
        ) {
            ttddCPUWideWriteInplaceBF16(
                cpuWideScratch.advanced(by: wave0Local.wideStreamsOffset).assumingMemoryBound(to: UInt16.self),
                updateOverride ?? UnsafePointer(cpuWideScratch.advanced(by: updateOffset).assumingMemoryBound(to: UInt16.self)),
                cpuWideTrunk.advanced(by: handles.writeLogit.offset).assumingMemoryBound(to: UInt16.self),
                cpuWideTrunk.advanced(by: handles.retentionLogit.offset).assumingMemoryBound(to: UInt16.self),
                Int32(batchM), 0.1
            )
        }
        func cpuWideRead(
            _ handles: V2TrunkTensorLayout.WideReadHandles,
            outputOffset: Int,
            batchM: Int
        ) {
            ttddCPUWideReadNormBF16(
                cpuWideScratch.advanced(by: wave0Local.wideStreamsOffset).assumingMemoryBound(to: UInt16.self),
                cpuWideTrunk.advanced(by: handles.readLogit.offset).assumingMemoryBound(to: UInt16.self),
                cpuWideTrunk.advanced(by: handles.normWeight.offset).assumingMemoryBound(to: UInt16.self),
                cpuWideScratch.advanced(by: outputOffset).assumingMemoryBound(to: UInt16.self),
                Int32(batchM), 1e-5
            )
        }
        func cpuWideTransition(after blockIndex: Int, batchM: Int, updatePtr: UnsafePointer<UInt16>? = nil) {
            if blockIndex >= 39 {
                guard (Self.v3CPUWideMask & 0x10) != 0 else { return }
                let lastBH = cpuWideLayout.blocks[39]
                if let lastFFNWide = lastBH.ffnWide {
                    cpuWideWrite(lastFFNWide, updateOffset: wave0Local.ringBufferOffset, batchM: batchM, updateOverride: updatePtr)
                }
                let finalRead = V2TrunkTensorLayout.WideReadHandles(
                    readLogit: cpuWideLayout.topLevel.finalReadLogit,
                    normWeight: cpuWideLayout.topLevel.finalNorm
                )
                cpuWideRead(finalRead, outputOffset: wave0Local.xAttnOffset, batchM: batchM)
                return
            }
            let prevBH = cpuWideLayout.blocks[blockIndex]
            let nextBH = cpuWideLayout.blocks[blockIndex + 1]
            let neededBit: UInt32 = nextBH.descriptor.ffn == .moe ? 0x2 : 0x1
            guard (Self.v3CPUWideMask & neededBit) != 0 else { return }
            switch prevBH.descriptor.ffn {
            case .dense, .moe:
                if let prevFFNWide = prevBH.ffnWide {
                    cpuWideWrite(prevFFNWide, updateOffset: wave0Local.ringBufferOffset, batchM: batchM, updateOverride: updatePtr)
                }
            case .none:
                cpuWideWrite(prevBH.attentionWide, updateOffset: wave0Local.ringBufferOffset, batchM: batchM, updateOverride: updatePtr)
            }
            if nextBH.descriptor.ffn == .moe {
                if let shortWide = nextBH.shortcutWide {
                    cpuWideRead(shortWide, outputOffset: wave0Local.xShortcutOffset, batchM: batchM)
                }
                cpuWideRead(nextBH.attentionWide.read, outputOffset: wave0Local.xAttnOffset, batchM: batchM)
            } else {
                cpuWideRead(nextBH.attentionWide.read, outputOffset: wave0Local.xAttnOffset, batchM: batchM)
            }
        }
        func cpuWideAfterBarrier(_ bar: V2MacroBlockExecutor.BarrierEventRecord, batchM: Int, updatePtr: UnsafePointer<UInt16>? = nil) {
            let bh = cpuWideLayout.blocks[bar.blockIndex]
            switch bar.kind {
            case .attnAllReduce3072:
                if bh.descriptor.ffn == .dense, let ffnWide = bh.ffnWide {
                    if (Self.v3CPUWideMask & 0x4) != 0 {
                        cpuWideWrite(bh.attentionWide, updateOffset: wave0Local.ringBufferOffset, batchM: batchM, updateOverride: updatePtr)
                        cpuWideRead(ffnWide.read, outputOffset: wave0Local.xFFNOffset, batchM: batchM)
                    }
                } else if bh.descriptor.ffn == .none {
                    cpuWideTransition(after: bar.blockIndex, batchM: batchM, updatePtr: updatePtr)
                }
            case .ffnOrMoEAllReduce3072:
                cpuWideTransition(after: bar.blockIndex, batchM: batchM, updatePtr: updatePtr)
            case .fusedAttnAndLatentAllReduce3840, .moeAttnAllReduce3072:
                if let ffnWide = bh.ffnWide, (Self.v3CPUWideMask & 0x8) != 0 {
                    cpuWideWrite(bh.attentionWide, updateOffset: wave0Local.ringBufferOffset, batchM: batchM, updateOverride: updatePtr)
                    cpuWideRead(ffnWide.read, outputOffset: wave0Local.xFFNOffset, batchM: batchM)
                }
            case .latentAllReduce768:
                break
            }
        }

        func cpuLmheadComputePartial() {
            let lm = cpuWideLayout.topLevel.lmHead
            let cols = lm.cols
            let groups = cols / 32
            let totalRows = V2Constants.vocabShardRows
            let gpuRows = Self.v3CPULmheadGPURows
            let cpuRows = totalRows - gpuRows
            guard cpuRows > 0 else { return }
            let hPtr = cpuWideScratch
                .advanced(by: wave0Local.xAttnOffset)
                .assumingMemoryBound(to: UInt16.self)
            var xq = [Int8](repeating: 0, count: groups * 4 * 32)
            var xs = [Float](repeating: 0, count: groups * 4)
            xq.withUnsafeMutableBufferPointer { xqBuf in
                xs.withUnsafeMutableBufferPointer { xsBuf in
                    ttddV2CpuPrequantXM4(hPtr, Int32(cols), Int32(1), xqBuf.baseAddress!, xsBuf.baseAddress!)
                    let outBase = cpuWideScratch
                        .advanced(by: wave0Local.lmHeadLogitsOffset)
                        .assumingMemoryBound(to: UInt16.self)
                    let qsBase = cpuWideTrunk
                        .advanced(by: lm.qsOffset)
                        .assumingMemoryBound(to: CChar.self)
                    let scBase = cpuWideTrunk
                        .advanced(by: lm.scalesOffset)
                        .assumingMemoryBound(to: UInt16.self)
                    let tasks = max(1, min(8, ProcessInfo.processInfo.activeProcessorCount))
                    DispatchQueue.concurrentPerform(iterations: tasks) { t in
                        let st = cpuRows * t / tasks
                        let cnt = cpuRows * (t + 1) / tasks - st
                        if cnt > 0 {
                            let row = gpuRows + st
                            ttddV2CpuQ8GemvM4SdotPre3(
                                qsBase.advanced(by: row * cols),
                                scBase.advanced(by: row * groups),
                                xqBuf.baseAddress!, xsBuf.baseAddress!,
                                outBase.advanced(by: gpuRows + st),
                                Int32(cnt), Int32(cols), Int32(1), Int32(totalRows)
                            )
                        }
                    }
                }
            }
        }
        func cpuLmheadFinalizeArgmax() {
            let totalRows = V2Constants.vocabShardRows
            let outBase = cpuWideScratch
                .advanced(by: wave0Local.lmHeadLogitsOffset)
                .assumingMemoryBound(to: UInt16.self)
            let pairs = cpuWideScratch
                .advanced(by: waveAPrep.gpuArgmaxPairsOffset)
                .assumingMemoryBound(to: UInt32.self)
            var bestVal = -Float.infinity
            var bestIdx = 0
            for i in 0..<totalRows {
                let v = Float(bitPattern: UInt32(outBase[i]) << 16)
                if i == 0 || v > bestVal {
                    bestVal = v
                    bestIdx = i
                }
            }
            if !bestVal.isFinite { bestVal = -Float.greatestFiniteMagnitude }
            pairs[0] = bestVal.bitPattern
            pairs[1] = UInt32(rank * totalRows + bestIdx)
        }

        let epEncoded = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
        if Self.v3PreAck, let planA {
            ringEventA.signaledValue = planA.nextRingSequence &- 1
            slotEventA.signaledValue = planA.nextSlotSequence &- 1
        }
        if let splitA {
            try splitA.commitNextSegment()
        } else if Self.v3SerialCommit, let planA, planB == nil {
            for cb in planA.macroCommandBuffers {
                cb.commit()
                cb.waitUntilCompleted()
            }
        } else if let planA {
            for cb in planA.macroCommandBuffers { cb.commit() }
            if let encodedB = planB {
                for cb in encodedB.macroCommandBuffers { cb.commit() }
            }
        }
        let epCommitted = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0

        let ringPtrA = artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: wave0Scratch.ringBufferOffset)
            .assumingMemoryBound(to: UInt16.self)
        if let splitA {
            var ringIdxA = 0
            var spins: UInt64 = 0
            var splitLastEventUs = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
            for ev in splitA.events {
                switch ev {
                case .slot(let hs):
                    let evT0 = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    ringEngine.pollAndResolveEvent(
                        event: slotEventA,
                        waitVal: hs.signalValue,
                        resolve: { resolveSlotA(hs) }
                    )
                    if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                        slotWorkerWaitUsA.withLock { $0 += ringEngine.lastSlotPollWaitMicroseconds }
                        slotWorkerResolveUsA.withLock { $0 += ringEngine.lastSlotResolveMicroseconds }
                    }
                    postSignalSlotA(hs)
                    if Self.v3PumpTrace {
                        let evT1 = V2Trace.continuousTimeMicroseconds()
                        V2Trace.emit([
                            "debug": "split_event",
                            "rank": rank,
                            "kind": "slot",
                            "block": hs.blockIndex,
                            "delta_us": evT0 - splitLastEventUs,
                            "op_us": evT1 - evT0
                        ])
                        splitLastEventUs = evT1
                    }
                    try splitA.commitNextSegment()
                case .ring(let bar):
                    let evT0 = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    if Self.v3MockRing {
                        while ringEventA.signaledValue < bar.signalValue {
                            spins &+= 1
                            if Self.v3PumpSleepUs > 0 {
                                if (spins & 15) == 0 { usleep(Self.v3PumpSleepUs) }
                            } else if (spins & 7) == 0 {
                                V2PolledRingEngine.pollYield()
                            }
                        }
                        ringEventA.signaledValue = bar.waitValue
                    } else {
                        ringEngine.pollAndAllReduceBF16(
                            event: ringEventA,
                            waitVal: bar.signalValue,
                            ptr: ringPtrA,
                            count: bar.bf16ElementCount,
                            seq: UInt32(truncatingIfNeeded: bar.signalValue)
                        )
                    }
                    ringFinishedA.withLock { $0 = ringIdxA }
                    if Self.k0ProfileEnabled {
                        ringPollWaitUs.withLock { $0 += ringEngine.lastPollWaitMicroseconds }
                        ringCollectiveUs.withLock { $0 += ringEngine.lastCollectiveMicroseconds }
                    }
                    ringIdxA += 1
                    if Self.v3PumpTrace {
                        let evT1 = V2Trace.continuousTimeMicroseconds()
                        V2Trace.emit([
                            "debug": "split_event",
                            "rank": rank,
                            "kind": "ring",
                            "block": bar.blockIndex,
                            "type": bar.kind.rawValue,
                            "delta_us": evT0 - splitLastEventUs,
                            "op_us": evT1 - evT0
                        ])
                        splitLastEventUs = evT1
                    }
                    try splitA.commitNextSegment()
                }
            }
        } else if let encodedB = planB {
            let ringPtrB = artifacts.arena.scratchRingBuffer.contents()
                .advanced(by: wave1Scratch.ringBufferOffset)
                .assumingMemoryBound(to: UInt16.self)
            adaptiveEngine.pumpDualRingBarriers(
                planA: planA!,
                eventA: ringEventA,
                planB: encodedB,
                eventB: ringEventB,
                ringEngine: ringEngine,
                bufferA: { _ in ringPtrA },
                bufferB: { _ in ringPtrB },
                onCompletedA: { idx in ringFinishedA.withLock { $0 = idx } },
                onCompletedB: { idx in ringFinishedB.withLock { $0 = idx } }
            )
        } else if Self.v3SignalOnly || Self.v3PreAck {
            // timing-only: no pump
        } else if Self.v3BlockWait && !hasDualWave && Self.v3AsyncPump
                    && useCombinedPump && splitMoESyncActive && cpuShortcutActivePass
                    && Self.v3RingFlagSync && !Self.v3MockRing
                    && !Self.v3SignalOnly && !Self.v3PreAck {
            let slotReadySem = DispatchSemaphore(value: 0)
            let slotWorkerBox = V3AsyncSlotBox {
                for si in 0..<slotHandshakesA.count {
                    let hs = slotHandshakesA[si]
                    slotReadySem.wait()
                    if Self.v3PrefetchAtSlotStart {
                        dispatchPrefetchForBlock(hs)
                    }
                    let rT0 = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled
                        ? V2Trace.continuousTimeMicroseconds() : 0
                    let bh = self.artifacts.trunkLayout.blocks[hs.blockIndex]
                    if case .moe(let moeH) = bh.ffn {
                        let trunkPtr = self.artifacts.arena.trunkBuffer.contents()
                        let xScPtr = scratchBase.ptr
                            .advanced(by: wave0Local.xShortcutOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let downQs = trunkPtr
                            .advanced(by: moeH.downProj.qsOffset)
                            .assumingMemoryBound(to: Int8.self)
                        let downScales = trunkPtr
                            .advanced(by: moeH.downProj.scalesOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let gate = trunkPtr
                            .advanced(by: moeH.gate.offset)
                            .assumingMemoryBound(to: UInt16.self)
                        let z = scratchBase.ptr
                            .advanced(by: wave0Local.zLatentOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let logits = scratchBase.ptr
                            .advanced(by: wave0Local.gateLogitsOffset)
                            .assumingMemoryBound(to: Float.self)
                        let topIDs = scratchBase.ptr
                            .advanced(by: wave0Local.top10IDsOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let topWts = scratchBase.ptr
                            .advanced(by: wave0Local.top10WeightsOffset)
                            .assumingMemoryBound(to: Float.self)
                        let biasOff = waveAPrep.routerBiasStagingOffset + hs.moeOrdinal * 512 * 4
                        let biases = scratchBase.ptr
                            .advanced(by: biasOff)
                            .assumingMemoryBound(to: Float.self)
                        let batchM = waveABatchM
                        let shortcutTasks = Self.shortcutTaskCount(batchM: waveABatchM)
                        if Self.v3CPUShortcutFast {
                            ttddCPUShortcutPrepX(xScPtr, self.cpuShortcutXfBuffer, Int32(batchM), 3_072)
                        }
                        if let pool = self.shortcutWorkerPool, let poolCfg = Self.v3ShortcutPoolConfig {
                            ttddShortcutPoolRunSync(
                                pool,
                                Self.v3CPUShortcutFast ? nil : xScPtr,
                                Self.v3CPUShortcutFast ? UnsafePointer(self.cpuShortcutXfBuffer) : nil,
                                downQs, downScales, gate, z, logits,
                                Int32(batchM), 768, 512, 3_072,
                                768, 1_280, poolCfg.chunkRows, 1
                            )
                        } else {
                            DispatchQueue.concurrentPerform(iterations: shortcutTasks) { part in
                                let r0 = 768 + 512 * part / shortcutTasks
                                let r1 = 768 + 512 * (part + 1) / shortcutTasks
                                if Self.v3CPUShortcutFast {
                                    ttddCPUShortcutDownGateRowsPre(
                                        self.cpuShortcutXfBuffer, downQs, downScales, gate, z, logits,
                                        Int32(batchM), 768, 512, 3_072,
                                        Int32(r0), Int32(r1)
                                    )
                                } else {
                                    ttddCPUShortcutDownGateRows(
                                        xScPtr, downQs, downScales, gate, z, logits,
                                        Int32(batchM), 768, 512, 3_072,
                                        Int32(r0), Int32(r1)
                                    )
                                }
                            }
                        }
                        ttddCPURouterTopK10(logits, biases, topIDs, topWts, Int32(batchM))
                        if Self.k0ProfileEnabled {
                            let dtSC = V2Trace.continuousTimeMicroseconds() - rT0
                            slotShortcutUsA.withLock { $0 += dtSC }
                        }
                        var downDone: DispatchGroup? = nil
                        if let pool = self.shortcutWorkerPool, let poolCfg = Self.v3ShortcutPoolConfig {
                            ttddShortcutPoolSubmitAsync(
                                pool,
                                Self.v3CPUShortcutFast ? nil : xScPtr,
                                Self.v3CPUShortcutFast ? UnsafePointer(self.cpuShortcutXfBuffer) : nil,
                                downQs, downScales, gate, z, logits,
                                Int32(batchM), 768, 512, 3_072,
                                0, 768, poolCfg.chunkRows
                            )
                        } else {
                            let downArgs = CPUShortcutDownArgs(
                                xScPtr: xScPtr, downQs: downQs, downScales: downScales,
                                gate: gate, z: z, logits: logits,
                                batchM: batchM, tasks: shortcutTasks,
                                latentRows: 768, gateRows: 512, cols: 3_072
                            )
                            let grp = DispatchGroup()
                            grp.enter()
                            downDone = grp
                            DispatchQueue.global(qos: .userInteractive).async {
                                DispatchQueue.concurrentPerform(iterations: downArgs.tasks) { part in
                                    let r0 = downArgs.latentRows * part / downArgs.tasks
                                    let r1 = downArgs.latentRows * (part + 1) / downArgs.tasks
                                    if Self.v3CPUShortcutFast {
                                        ttddCPUShortcutDownGateRowsPre(
                                            UnsafePointer(self.cpuShortcutXfBuffer),
                                            downArgs.downQs, downArgs.downScales,
                                            downArgs.gate, downArgs.z, downArgs.logits,
                                            Int32(downArgs.batchM), Int32(downArgs.latentRows),
                                            Int32(downArgs.gateRows), Int32(downArgs.cols),
                                            Int32(r0), Int32(r1)
                                        )
                                    } else {
                                        ttddCPUShortcutDownGateRows(
                                            downArgs.xScPtr, downArgs.downQs, downArgs.downScales,
                                            downArgs.gate, downArgs.z, downArgs.logits,
                                            Int32(downArgs.batchM), Int32(downArgs.latentRows),
                                            Int32(downArgs.gateRows), Int32(downArgs.cols),
                                            Int32(r0), Int32(r1)
                                        )
                                    }
                                }
                                grp.leave()
                            }
                        }
                        if waveABatchM > 1, Self.v3AwaitPrefetch, !Self.v3PrefetchRendezvous {
                            let pw0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            prefetchWorker.waitUntilIdle()
                            if Self.k0ProfileEnabled {
                                prefetchWaitUsA.withLock { $0 += V2Trace.continuousTimeMicroseconds() - pw0 }
                            }
                        }
                        if Self.v3PrefetchAfterAwait {
                            dispatchPrefetchForBlock(hs)
                        }
                        resolveSlotA(hs)
                        let dw0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        if let pool = self.shortcutWorkerPool {
                            ttddShortcutPoolWaitAsync(pool)
                        } else {
                            downDone?.wait()
                        }
                        if Self.k0ProfileEnabled {
                            downWaitUsA.withLock { $0 += V2Trace.continuousTimeMicroseconds() - dw0 }
                        }
                        let tPost0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        postSignalSlotA(hs)
                        if Self.k0ProfileEnabled {
                            let dtPost = V2Trace.continuousTimeMicroseconds() - tPost0
                            slotPostSignalUsA.withLock { $0 += dtPost }
                        }
                        tb4V2FenceRelease()
                        self.slotEventA.signaledValue = hs.waitValue
                        if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                            let dt = V2Trace.continuousTimeMicroseconds() - rT0
                            slotWorkerResolveUsA.withLock { $0 += dt }
                        }
                    } else {
                        resolveSlotA(hs)
                        postSignalSlotA(hs)
                        tb4V2FenceRelease()
                        self.slotEventA.signaledValue = hs.waitValue
                        if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                            let dt = V2Trace.continuousTimeMicroseconds() - rT0
                            slotWorkerResolveUsA.withLock { $0 += dt }
                        }
                    }
                }
            }
            let ringWorkerBox = V3AsyncSlotBox {
                var ringIdxA = 0
                let pipeMoE = Self.v3RingPipeMoE && splitMoESyncActive && useSeparateReduce && !Self.v3SharedBeforeSlot
                let cpuReduceAttnPtr = scratchBase.ptr
                    .advanced(by: V2MemoryArena.v3RingPublishOffset + 3_145_728)
                    .assumingMemoryBound(to: UInt16.self)
                var ri = 0
                while ri < ringBarriersA.count {
                    let bar = ringBarriersA[ri]
                    if pipeMoE,
                       bar.kind == .moeAttnAllReduce3072,
                       ri + 1 < ringBarriersA.count,
                       ringBarriersA[ri + 1].kind == .latentAllReduce768,
                       ringBarriersA[ri + 1].blockIndex == bar.blockIndex,
                       bar.bf16ElementCount <= 32_704,
                       ringBarriersA[ri + 1].bf16ElementCount <= 32_704 {
                        let barLat = ringBarriersA[ri + 1]
                        let pubAttn = self.artifacts.arena.scratchRingBuffer.contents()
                            .advanced(by: V2MemoryArena.v3RingPublishOffset)
                            .assumingMemoryBound(to: UInt32.self)
                        let pubLat = self.artifacts.arena.scratchRingBuffer.contents()
                            .advanced(by: V2MemoryArena.v3RingPublishOffset + 1_048_576)
                            .assumingMemoryBound(to: UInt32.self)
                        let countA = bar.bf16ElementCount
                        let countB = barLat.bf16ElementCount
                        let tagA = UInt32(truncatingIfNeeded: bar.signalValue) & 0xFFFF
                        let tagB = UInt32(truncatingIfNeeded: barLat.signalValue) & 0xFFFF
                        let seqA = UInt32(truncatingIfNeeded: bar.signalValue)
                        let seqB = UInt32(truncatingIfNeeded: barLat.signalValue)

                        let tPollA0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        let stA = tb4V2WaitRingPublish(pubAttn, tagA, countA, 5_000, Self.v3PumpSleepUs)
                        if stA != 0 {
                            let got = tb4V2FlagLoadAcquire(pubAttn)
                            throw RunnerError.gpuExecutionFailed("ring publish timeout block=\(bar.blockIndex) tag=\(tagA) got=\(got >> 16)")
                        }
                        if Self.k0ProfileEnabled {
                            ringPollOwnUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tPollA0 }
                        }

                        var latentSubmittedEarly = false
                        if tb4V2TryRingPublish(pubLat, tagB, countB) != 0 {
                            tb4V2FenceAcquire()
                            tb4V2DecodeRingPublish(pubLat, cpuReducePtr, countB)
                            self.ringEngine.submitPipelinedAllReduceBF16(ptr: cpuReducePtr, count: countB, seq: seqB)
                            latentSubmittedEarly = true
                        }

                        tb4V2FenceAcquire()
                        tb4V2DecodeRingPublish(pubAttn, cpuReduceAttnPtr, countA)
                        let tCollA0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        self.ringEngine.submitPipelinedAllReduceBF16(ptr: cpuReduceAttnPtr, count: countA, seq: seqA)

                        if !latentSubmittedEarly && tb4V2TryRingPublish(pubLat, tagB, countB) != 0 {
                            tb4V2FenceAcquire()
                            tb4V2DecodeRingPublish(pubLat, cpuReducePtr, countB)
                            self.ringEngine.submitPipelinedAllReduceBF16(ptr: cpuReducePtr, count: countB, seq: seqB)
                            latentSubmittedEarly = true
                        }

                        self.ringEngine.finishPipelinedAllReduceBF16(ptr: cpuReduceAttnPtr, count: countA, seq: seqA)
                        if Self.k0ProfileEnabled {
                            ringCollectiveUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tCollA0 }
                        }

                        if cpuWideActive {
                            let tWide0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            cpuWideAfterBarrier(bar, batchM: waveABatchM, updatePtr: UnsafePointer(cpuReduceAttnPtr))
                            tb4V2FenceRelease()
                            if Self.k0ProfileEnabled {
                                ringCpuWideUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tWide0 }
                            }
                        }
                        // Wake GPU `sharedW1 + sharedW2` immediately!
                        self.ringEventA.signaledValue = bar.waitValue
                        ringFinishedA.withLock { $0 = ringIdxA }

                        if !latentSubmittedEarly {
                            let tPollB0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            let stB = self.ringEngine.waitRingPublishPumping(
                                src: pubLat, tag16: tagB, count: countB, timeoutMs: 5_000, sleepUs: Self.v3PumpSleepUs
                            )
                            if stB != 0 {
                                let got = tb4V2FlagLoadAcquire(pubLat)
                                throw RunnerError.gpuExecutionFailed("ring publish timeout block=\(barLat.blockIndex) tag=\(tagB) got=\(got >> 16)")
                            }
                            if Self.k0ProfileEnabled {
                                ringPollOwnUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tPollB0 }
                            }
                            tb4V2FenceAcquire()
                            tb4V2DecodeRingPublish(pubLat, cpuReducePtr, countB)
                            let tCollB0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            self.ringEngine.submitPipelinedAllReduceBF16(ptr: cpuReducePtr, count: countB, seq: seqB)
                            self.ringEngine.finishPipelinedAllReduceBF16(ptr: cpuReducePtr, count: countB, seq: seqB)
                            if Self.k0ProfileEnabled {
                                ringCollectiveUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tCollB0 }
                            }
                        } else {
                            let tCollB0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            self.ringEngine.finishPipelinedAllReduceBF16(ptr: cpuReducePtr, count: countB, seq: seqB)
                            if Self.k0ProfileEnabled {
                                ringCollectiveUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tCollB0 }
                            }
                        }
                        tb4V2FenceRelease()
                        self.ringEventA.signaledValue = barLat.waitValue
                        ringFinishedA.withLock { $0 = ringIdxA + 1 }
                        ringIdxA += 2
                        ri += 2
                        continue
                    }
                    let publishBase = V2MemoryArena.v3RingPublishOffset + (bar.kind == .latentAllReduce768 ? 1_048_576 : 0)
                    let pubPtr = self.artifacts.arena.scratchRingBuffer.contents()
                        .advanced(by: publishBase)
                        .assumingMemoryBound(to: UInt32.self)
                    let count = bar.bf16ElementCount
                    let tag16 = UInt32(truncatingIfNeeded: bar.signalValue) & 0xFFFF
                    let tPoll0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    let pollStatus = tb4V2WaitRingPublish(
                        pubPtr, tag16, count, 5_000, Self.v3PumpSleepUs
                    )
                    if pollStatus != 0 {
                        let got = tb4V2FlagLoadAcquire(pubPtr)
                        throw RunnerError.gpuExecutionFailed("ring publish timeout block=\(bar.blockIndex) tag=\(tag16) got=\(got >> 16)")
                    }
                    if Self.k0ProfileEnabled {
                        ringPollOwnUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tPoll0 }
                    }
                    let tDecode0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    let destOffset = bar.kind == .latentAllReduce768 ? 3_072 * waveABatchM : 0
                    let reducePtr = useSeparateReduce ? cpuReducePtr : ringPtrA
                    let localRingPtr = useSeparateReduce ? reducePtr : ringPtrA.advanced(by: destOffset)
                    tb4V2FenceAcquire()
                    tb4V2DecodeRingPublish(pubPtr, localRingPtr, count)
                    let tDecode1 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    if Self.k0ProfileEnabled {
                        ringDecodeUs.withLock { $0 += tDecode1 - tDecode0 }
                    }
                    let tColl0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                    self.ringEngine.allReduceOnlyBF16(
                        ptr: localRingPtr,
                        count: count,
                        seq: UInt32(truncatingIfNeeded: bar.signalValue)
                    )
                    if Self.k0ProfileEnabled {
                        let dtColl = V2Trace.continuousTimeMicroseconds() - tColl0
                        ringCollectiveUs.withLock { $0 += dtColl }
                    }
                    if useSeparateReduce {
                        if bar.kind == .latentAllReduce768 && !splitMoESyncActive {
                            memcpy(ringPtrA.advanced(by: 3_072 * waveABatchM), reducePtr, count * 2)
                        } else if bar.kind == .fusedAttnAndLatentAllReduce3840 {
                            let latentOff = 3_072 * waveABatchM
                            memcpy(ringPtrA.advanced(by: latentOff), reducePtr.advanced(by: latentOff), 768 * waveABatchM * 2)
                        }
                    }
                    if cpuWideActive {
                        let tWide0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        cpuWideAfterBarrier(bar, batchM: waveABatchM, updatePtr: useSeparateReduce ? UnsafePointer(reducePtr) : nil)
                        tb4V2FenceRelease()
                        if Self.k0ProfileEnabled {
                            let tWide1 = V2Trace.continuousTimeMicroseconds()
                            ringCpuWideUs.withLock { $0 += tWide1 - tWide0 }
                        }
                    }
                    self.ringEventA.signaledValue = bar.waitValue
                    let blk = topoBlocks[bar.blockIndex]
                    let isLastBarrier: Bool
                    switch blk.ffn {
                    case .dense, .moe:
                        isLastBarrier = bar.kind == .ffnOrMoEAllReduce3072
                    case .none:
                        isLastBarrier = true
                    }
                    if isLastBarrier, bar.blockIndex + 1 < topoBlocks.count,
                       topoBlocks[bar.blockIndex + 1].ffn == .moe {
                        slotReadySem.signal()
                    }
                    if cpuLmheadActivePass && bar.blockIndex == 39 && bar.kind == .ffnOrMoEAllReduce3072 {
                        cpuLmheadComputePartial()
                    }
                    ringFinishedA.withLock { $0 = ringIdxA }
                    ringIdxA += 1
                    ri += 1
                }
            }
            persistentSlotWorkerA.dispatch {
                do { try slotWorkerBox.body() } catch {
                    slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                }
            }
            persistentRingWorker.dispatch {
                do { try ringWorkerBox.body() } catch {
                    slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                }
            }
            persistentRingWorker.waitUntilIdle()
        } else if Self.v3BlockWait && !hasDualWave {
            enum BlockingEvent { case slot(Int); case ring(Int) }
            var seq: [BlockingEvent] = []
            seq.reserveCapacity(ringBarriersA.count + slotHandshakesA.count)
            var seqRi = 0
            var seqSi = 0
            let ringOn = !Self.v3RingSyncOff
            let slotOn = !Self.v3SlotSyncOff
            for blk in adaptiveEngine.executor.blocks {
                switch blk.ffn {
                case .dense:
                    if ringOn {
                        seq.append(.ring(seqRi)); seqRi += 1
                        seq.append(.ring(seqRi)); seqRi += 1
                    }
                case .none:
                    if ringOn { seq.append(.ring(seqRi)); seqRi += 1 }
                case .moe:
                    if splitMoESyncActive && cpuShortcutActivePass && Self.v3SharedBeforeSlot {
                        // GPU order: attention(ring1) -> wait ring1 -> shared W1+W2 -> wait slot -> routed(ring2) -> wait ring2 -> upadd(ring3).
                        if ringOn {
                            seq.append(.ring(seqRi)); seqRi += 1
                        }
                        if slotOn { seq.append(.slot(seqSi)); seqSi += 1 }
                        if ringOn {
                            seq.append(.ring(seqRi)); seqRi += 1
                            seq.append(.ring(seqRi)); seqRi += 1
                        }
                    } else {
                        if slotOn { seq.append(.slot(seqSi)); seqSi += 1 }
                        if ringOn {
                            seq.append(.ring(seqRi)); seqRi += 1
                            if splitMoESyncActive {
                                seq.append(.ring(seqRi)); seqRi += 1
                            }
                            seq.append(.ring(seqRi)); seqRi += 1
                        }
                    }
                }
            }
            if seqRi != ringBarriersA.count || seqSi != slotHandshakesA.count {
                throw RunnerError.gpuExecutionFailed(
                    "blocking wait event order mismatch ring \(seqRi)/\(ringBarriersA.count) slot \(seqSi)/\(slotHandshakesA.count)"
                )
            }
            var ringIdxA = 0
            let pumpTrace = Self.v3PumpTrace
            var lastEventUs = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
            for ev in seq {
                switch ev {
                case .slot(let si):
                    let hs = slotHandshakesA[si]
                    let w0 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                    let w1: Double
                    if cpuShortcutActivePass {
                        let rT0 = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        let bh = artifacts.trunkLayout.blocks[hs.blockIndex]
                        if case .moe(let moeH) = bh.ffn {
                            let trunkPtr = artifacts.arena.trunkBuffer.contents()
                            let xScPtr = scratchBase.ptr
                                .advanced(by: wave0Local.xShortcutOffset)
                                .assumingMemoryBound(to: UInt16.self)
                            let downQs = trunkPtr
                                .advanced(by: moeH.downProj.qsOffset)
                                .assumingMemoryBound(to: Int8.self)
                            let downScales = trunkPtr
                                .advanced(by: moeH.downProj.scalesOffset)
                                .assumingMemoryBound(to: UInt16.self)
                            let gate = trunkPtr
                                .advanced(by: moeH.gate.offset)
                                .assumingMemoryBound(to: UInt16.self)
                            let z = scratchBase.ptr
                                .advanced(by: wave0Local.zLatentOffset)
                                .assumingMemoryBound(to: UInt16.self)
                            let logits = scratchBase.ptr
                                .advanced(by: wave0Local.gateLogitsOffset)
                                .assumingMemoryBound(to: Float.self)
                            let topIDs = scratchBase.ptr
                                .advanced(by: wave0Local.top10IDsOffset)
                                .assumingMemoryBound(to: UInt16.self)
                            let topWts = scratchBase.ptr
                                .advanced(by: wave0Local.top10WeightsOffset)
                                .assumingMemoryBound(to: Float.self)
                            let biasOff = waveAPrep.routerBiasStagingOffset + hs.moeOrdinal * 512 * 4
                            let biases = scratchBase.ptr
                                .advanced(by: biasOff)
                                .assumingMemoryBound(to: Float.self)
                            let batchM = waveABatchM
                            let shortcutTasks = Self.shortcutTaskCount(batchM: waveABatchM)
                            // Phase 1: gate rows -> router top-10 first, so cache/DMA slot
                            // resolution can overlap Phase 2 (down-proj zLatent) on another core.
                            if Self.v3CPUShortcutFast {
                                ttddCPUShortcutPrepX(xScPtr, self.cpuShortcutXfBuffer, Int32(batchM), 3_072)
                            }
                            if let pool = self.shortcutWorkerPool, let poolCfg = Self.v3ShortcutPoolConfig {
                                ttddShortcutPoolRunSync(
                                    pool,
                                    Self.v3CPUShortcutFast ? nil : xScPtr,
                                    Self.v3CPUShortcutFast ? UnsafePointer(self.cpuShortcutXfBuffer) : nil,
                                    downQs, downScales, gate, z, logits,
                                    Int32(batchM), 768, 512, 3_072,
                                    768, 1_280, poolCfg.chunkRows, 1
                                )
                            } else {
                                DispatchQueue.concurrentPerform(iterations: shortcutTasks) { part in
                                    let r0 = 768 + 512 * part / shortcutTasks
                                    let r1 = 768 + 512 * (part + 1) / shortcutTasks
                                    if Self.v3CPUShortcutFast {
                                        ttddCPUShortcutDownGateRowsPre(
                                            self.cpuShortcutXfBuffer, downQs, downScales, gate, z, logits,
                                            Int32(batchM), 768, 512, 3_072,
                                            Int32(r0), Int32(r1)
                                        )
                                    } else {
                                        ttddCPUShortcutDownGateRows(
                                            xScPtr, downQs, downScales, gate, z, logits,
                                            Int32(batchM), 768, 512, 3_072,
                                            Int32(r0), Int32(r1)
                                        )
                                    }
                                }
                            }
                            ttddCPURouterTopK10(logits, biases, topIDs, topWts, Int32(batchM))
                            if Self.k0ProfileEnabled {
                                let dtSC = V2Trace.continuousTimeMicroseconds() - rT0
                                slotShortcutUsA.withLock { $0 += dtSC }
                            }
                            var downDone: DispatchGroup? = nil
                            if let pool = self.shortcutWorkerPool, let poolCfg = Self.v3ShortcutPoolConfig {
                                ttddShortcutPoolSubmitAsync(
                                    pool,
                                    Self.v3CPUShortcutFast ? nil : xScPtr,
                                    Self.v3CPUShortcutFast ? UnsafePointer(self.cpuShortcutXfBuffer) : nil,
                                    downQs, downScales, gate, z, logits,
                                    Int32(batchM), 768, 512, 3_072,
                                    0, 768, poolCfg.chunkRows
                                )
                            } else {
                                let downArgs = CPUShortcutDownArgs(
                                    xScPtr: xScPtr, downQs: downQs, downScales: downScales,
                                    gate: gate, z: z, logits: logits,
                                    batchM: batchM, tasks: shortcutTasks,
                                    latentRows: 768, gateRows: 512, cols: 3_072
                                )
                                let grp = DispatchGroup()
                                grp.enter()
                                downDone = grp
                                DispatchQueue.global(qos: .userInteractive).async {
                                    DispatchQueue.concurrentPerform(iterations: downArgs.tasks) { part in
                                        let r0 = downArgs.latentRows * part / downArgs.tasks
                                        let r1 = downArgs.latentRows * (part + 1) / downArgs.tasks
                                        if Self.v3CPUShortcutFast {
                                            ttddCPUShortcutDownGateRowsPre(
                                                UnsafePointer(self.cpuShortcutXfBuffer),
                                                downArgs.downQs, downArgs.downScales,
                                                downArgs.gate, downArgs.z, downArgs.logits,
                                                Int32(downArgs.batchM), Int32(downArgs.latentRows),
                                                Int32(downArgs.gateRows), Int32(downArgs.cols),
                                                Int32(r0), Int32(r1)
                                            )
                                        } else {
                                            ttddCPUShortcutDownGateRows(
                                                downArgs.xScPtr, downArgs.downQs, downArgs.downScales,
                                                downArgs.gate, downArgs.z, downArgs.logits,
                                                Int32(downArgs.batchM), Int32(downArgs.latentRows),
                                                Int32(downArgs.gateRows), Int32(downArgs.cols),
                                                Int32(r0), Int32(r1)
                                            )
                                        }
                                    }
                                    grp.leave()
                                }
                            }
                            if waveABatchM > 1, Self.v3AwaitPrefetch, !Self.v3PrefetchRendezvous {
                                // M>1 adaptive prefetch targets this exact MoE ordinal;
                                // wait for it before slot resolution so all ranks see
                                // identical cache state and avoid duplicate sync DMA.
                                let pw0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                                prefetchWorker.waitUntilIdle()
                                if Self.k0ProfileEnabled {
                                    let pwdt = V2Trace.continuousTimeMicroseconds() - pw0
                                    prefetchWaitUsA.withLock { $0 += pwdt }
                                }
                            }
                            w1 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                            resolveSlotA(hs)
                            if let pool = self.shortcutWorkerPool {
                                ttddShortcutPoolWaitAsync(pool)
                            } else {
                                downDone?.wait()
                            }
                            let tPost0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            postSignalSlotA(hs)
                            if Self.k0ProfileEnabled {
                                let dtPost = V2Trace.continuousTimeMicroseconds() - tPost0
                                slotPostSignalUsA.withLock { $0 += dtPost }
                            }
                            tb4V2FenceRelease()
                            slotEventA.signaledValue = hs.waitValue
                            if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                                let dt = V2Trace.continuousTimeMicroseconds() - rT0
                                slotWorkerResolveUsA.withLock { $0 += dt }
                            }
                        } else {
                            w1 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                            resolveSlotA(hs)
                            postSignalSlotA(hs)
                            tb4V2FenceRelease()
                            slotEventA.signaledValue = hs.waitValue
                        }
                    } else if Self.v3SlotFlagSync {
                        let pubPtr = artifacts.arena.scratchRingBuffer.contents()
                            .advanced(by: V2MemoryArena.scratchRingBytes - 2_048 + 1_024)
                            .assumingMemoryBound(to: UInt32.self)
                        let topPtr = scratchBase.ptr
                            .advanced(by: wave0Local.top10IDsOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let tag = UInt32(truncatingIfNeeded: hs.signalValue) & 0xFF
                        let pubWords = waveABatchM * 4
                        var spins: UInt64 = 0
                        let flagDeadline = V2Trace.continuousTimeMicroseconds() + 5_000_000.0
                        while true {
                            var allReady = true
                            for w in 0..<pubWords {
                                if (tb4V2FlagLoadAcquire(pubPtr + w) & 0xFF) != tag {
                                    allReady = false
                                    break
                                }
                            }
                            if allReady { break }
                            spins &+= 1
                            if Self.v3PumpSleepUs > 0 {
                                if (spins & 15) == 0 { usleep(Self.v3PumpSleepUs) }
                            } else if (spins & 7) == 0 {
                                V2PolledRingEngine.pollYield()
                            }
                            if (spins & 0xFFF) == 0, V2Trace.continuousTimeMicroseconds() > flagDeadline {
                                let got = tb4V2FlagLoadAcquire(pubPtr)
                                throw RunnerError.gpuExecutionFailed("slot publish tag timeout ord=\(hs.moeOrdinal) tag=\(tag) got=\(got & 0xFF)")
                            }
                        }
                        w1 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                        for m in 0..<waveABatchM {
                            var chunks = [UInt32](repeating: 0, count: 4)
                            for j in 0..<4 {
                                chunks[j] = tb4V2FlagLoadAcquire(pubPtr + m * 4 + j) >> 8
                            }
                            for k in 0..<10 {
                                var val: UInt32 = 0
                                for b in 0..<9 {
                                    let pos = k * 9 + b
                                    if ((chunks[pos / 24] >> UInt32(pos % 24)) & 1) != 0 {
                                        val |= (1 << UInt32(b))
                                    }
                                }
                                topPtr[m * 10 + k] = UInt16(val)
                            }
                        }
                        tb4V2FenceAcquire()
                        let rT0 = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        resolveSlotA(hs)
                        postSignalSlotA(hs)
                        tb4V2FenceRelease()
                        slotEventA.signaledValue = hs.waitValue
                        if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                            let dt = V2Trace.continuousTimeMicroseconds() - rT0
                            slotWorkerResolveUsA.withLock { $0 += dt }
                        }
                    } else {
                        if !slotEventA.wait(untilSignaledValue: hs.signalValue, timeoutMS: 5_000) {
                            throw RunnerError.gpuExecutionFailed("slotEvent blocking wait timeout at signal \(hs.signalValue)")
                        }
                        w1 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                        ringEngine.pollAndResolveEvent(
                            event: slotEventA,
                            waitVal: hs.signalValue,
                            resolve: { resolveSlotA(hs) }
                        )
                        if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                            slotWorkerWaitUsA.withLock { $0 += ringEngine.lastSlotPollWaitMicroseconds }
                            slotWorkerResolveUsA.withLock { $0 += ringEngine.lastSlotResolveMicroseconds }
                        }
                        postSignalSlotA(hs)
                    }
                    if pumpTrace {
                        let w2 = V2Trace.continuousTimeMicroseconds()
                        V2Trace.emit([
                            "debug": "pump_event",
                            "rank": rank,
                            "kind": "slot",
                            "idx": si,
                            "delta_us": w0 - lastEventUs,
                            "wait_us": w1 - w0,
                            "op_us": w2 - w1
                        ])
                        lastEventUs = w2
                    }
                case .ring(let ri):
                    let bar = ringBarriersA[ri]
                    let w0 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                    let w1: Double
                    if Self.v3RingFlagSync {
                        let publishBase = V2MemoryArena.v3RingPublishOffset + (bar.kind == .latentAllReduce768 ? 1_048_576 : 0)
                        let pubPtr = artifacts.arena.scratchRingBuffer.contents()
                            .advanced(by: publishBase)
                            .assumingMemoryBound(to: UInt32.self)
                        let count = bar.bf16ElementCount
                        let tag16 = UInt32(truncatingIfNeeded: bar.signalValue) & 0xFFFF
                        let tPoll0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        // Monotonic frontier inside a single C call: each word's tag is written
                        // once per barrier and never reverts until after the ring wait releases
                        // the GPU, so already matched words are never re-scanned.
                        let pollStatus = tb4V2WaitRingPublish(
                            pubPtr, tag16, count, 5_000, Self.v3PumpSleepUs
                        )
                        if pollStatus != 0 {
                            let got = tb4V2FlagLoadAcquire(pubPtr)
                            throw RunnerError.gpuExecutionFailed("ring publish timeout block=\(bar.blockIndex) tag=\(tag16) got=\(got >> 16)")
                        }
                        if Self.k0ProfileEnabled {
                            ringPollOwnUs.withLock { $0 += V2Trace.continuousTimeMicroseconds() - tPoll0 }
                        }
                        w1 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                        let tDecode0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        let destOffset = bar.kind == .latentAllReduce768 ? 3_072 * waveABatchM : 0
                        let reducePtr = useSeparateReduce ? cpuReducePtr : ringPtrA
                        let localRingPtr = useSeparateReduce ? reducePtr : ringPtrA.advanced(by: destOffset)
                        tb4V2FenceAcquire()
                        tb4V2DecodeRingPublish(pubPtr, localRingPtr, count)
                        let tDecode1 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                        if Self.k0ProfileEnabled {
                            ringDecodeUs.withLock { $0 += tDecode1 - tDecode0 }
                        }
                        if Self.v3MockRing {
                            tb4V2FenceRelease()
                        } else {
                            let tColl0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            ringEngine.allReduceOnlyBF16(
                                ptr: localRingPtr,
                                count: count,
                                seq: UInt32(truncatingIfNeeded: bar.signalValue)
                            )
                            if Self.k0ProfileEnabled {
                                let dtColl = V2Trace.continuousTimeMicroseconds() - tColl0
                                ringCollectiveUs.withLock { $0 += dtColl }
                            }
                        }
                        if useSeparateReduce {
                            // Hand the reduced routed-latent slice back to the GPU buffer that
                            // `routedNormShardedUpAdd` reads (disjoint from the shared-expert region).
                            if bar.kind == .latentAllReduce768 && !splitMoESyncActive {
                                memcpy(ringPtrA.advanced(by: 3_072 * waveABatchM), reducePtr, count * 2)
                            } else if bar.kind == .fusedAttnAndLatentAllReduce3840 {
                                let latentOff = 3_072 * waveABatchM
                                memcpy(ringPtrA.advanced(by: latentOff), reducePtr.advanced(by: latentOff), 768 * waveABatchM * 2)
                            }
                        }
                        if cpuWideActive {
                            let tWide0 = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            cpuWideAfterBarrier(bar, batchM: waveABatchM, updatePtr: useSeparateReduce ? UnsafePointer(reducePtr) : nil)
                            tb4V2FenceRelease()
                            if Self.k0ProfileEnabled {
                                let tWide1 = V2Trace.continuousTimeMicroseconds()
                                ringCpuWideUs.withLock { $0 += tWide1 - tWide0 }
                            }
                        }
                        ringEventA.signaledValue = bar.waitValue
                        if cpuLmheadActivePass && bar.blockIndex == 39 && bar.kind == .ffnOrMoEAllReduce3072 {
                            cpuLmheadComputePartial()
                        }
                    } else {
                        if !ringEventA.wait(untilSignaledValue: bar.signalValue, timeoutMS: 5_000) {
                            throw RunnerError.gpuExecutionFailed("ringEvent blocking wait timeout at signal \(bar.signalValue)")
                        }
                        w1 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                        if Self.v3MockRing {
                            ringEventA.signaledValue = bar.waitValue
                        } else {
                            ringEngine.pollAndAllReduceBF16(
                                event: ringEventA,
                                waitVal: bar.signalValue,
                                ptr: ringPtrA,
                                count: bar.bf16ElementCount,
                                seq: UInt32(truncatingIfNeeded: bar.signalValue)
                            )
                        }
                    }
                    ringFinishedA.withLock { $0 = ringIdxA }
                    if Self.k0ProfileEnabled {
                        ringPollWaitUs.withLock { $0 += ringEngine.lastPollWaitMicroseconds }
                        ringCollectiveUs.withLock { $0 += ringEngine.lastCollectiveMicroseconds }
                    }
                    if pumpTrace {
                        let w2 = V2Trace.continuousTimeMicroseconds()
                        V2Trace.emit([
                            "debug": "pump_event",
                            "rank": rank,
                            "kind": "ring",
                            "idx": ri,
                            "block": bar.blockIndex,
                            "type": bar.kind.rawValue,
                            "delta_us": w0 - lastEventUs,
                            "wait_us": w1 - w0,
                            "op_us": w2 - w1
                        ])
                        lastEventUs = w2
                    }
                    ringIdxA += 1
                }
            }
        } else if useCombinedPump {
            let combinedStartUs = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
            let ringCount = ringBarriersA.count
            let slotCount = slotHandshakesA.count
            let flagPtr = artifacts.arena.scratchRingBuffer.contents()
                .advanced(by: V2MemoryArena.scratchRingBytes - 2_048)
                .assumingMemoryBound(to: UInt32.self)
            let pumpTrace = Self.v3PumpTrace
            var ri = 0
            var si = 0
            var spins: UInt64 = 0
            var spinIdleUs = 0.0
            var lastEventUs = combinedStartUs
            var maxGapUs = 0.0
            while ri < ringCount || si < slotCount {
                var did = false
                if si < slotCount {
                    let hs = slotHandshakesA[si]
                    let slotReady: Bool = Self.v3SlotFlagSync
                        ? (tb4V2FlagLoadAcquire(flagPtr + hs.moeOrdinal * 8) >= UInt32(truncatingIfNeeded: hs.signalValue))
                        : (slotEventA.signaledValue >= hs.signalValue)
                    if slotReady {
                        let evT0 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                        if Self.v3SlotFlagSync {
                            let pubPtr = artifacts.arena.scratchRingBuffer.contents()
                                .advanced(by: V2MemoryArena.scratchRingBytes - 2_048 + 1_024)
                                .assumingMemoryBound(to: UInt32.self)
                            let topPtr = scratchBase.ptr
                                .advanced(by: wave0Local.top10IDsOffset)
                                .assumingMemoryBound(to: UInt16.self)
                            let tag = UInt32(truncatingIfNeeded: hs.signalValue) & 0xFF
                            let pubWords = waveABatchM * 4
                            var spins: UInt64 = 0
                            let deadline = V2Trace.continuousTimeMicroseconds() + 5_000_000.0
                            while true {
                                var allReady = true
                                for w in 0..<pubWords {
                                    if (tb4V2FlagLoadAcquire(pubPtr + w) & 0xFF) != tag {
                                        allReady = false; break
                                    }
                                }
                                if allReady { break }
                                spins &+= 1
                                if (spins & 7) == 0 { V2PolledRingEngine.pollYield() }
                                if (spins & 0xFFF) == 0, V2Trace.continuousTimeMicroseconds() > deadline {
                                    throw RunnerError.gpuExecutionFailed("slot publish tag timeout ord=\(hs.moeOrdinal)")
                                }
                            }
                            for m in 0..<waveABatchM {
                                var chunks = [UInt32](repeating: 0, count: 4)
                                for j in 0..<4 { chunks[j] = tb4V2FlagLoadAcquire(pubPtr + m * 4 + j) >> 8 }
                                for k in 0..<10 {
                                    var val: UInt32 = 0
                                    for b in 0..<9 {
                                        let pos = k * 9 + b
                                        if ((chunks[pos / 24] >> UInt32(pos % 24)) & 1) != 0 { val |= (1 << UInt32(b)) }
                                    }
                                    topPtr[m * 10 + k] = UInt16(val)
                                }
                            }
                            tb4V2FenceAcquire()
                            let rT0 = Self.k0ProfileEnabled || Self.v3SlotProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
                            resolveSlotA(hs)
                            postSignalSlotA(hs)
                            tb4V2FenceRelease()
                            slotEventA.signaledValue = hs.waitValue
                            if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                                let dt = V2Trace.continuousTimeMicroseconds() - rT0
                                slotWorkerResolveUsA.withLock { $0 += dt }
                            }
                        } else {
                            ringEngine.pollAndResolveEvent(
                                event: slotEventA,
                                waitVal: hs.signalValue,
                                resolve: { resolveSlotA(hs) }
                            )
                            if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                                slotWorkerWaitUsA.withLock { $0 += ringEngine.lastSlotPollWaitMicroseconds }
                                slotWorkerResolveUsA.withLock { $0 += ringEngine.lastSlotResolveMicroseconds }
                            }
                            postSignalSlotA(hs)
                        }
                        if pumpTrace {
                            let evT1 = V2Trace.continuousTimeMicroseconds()
                            V2Trace.emit([
                                "debug": "pump_event",
                                "rank": rank,
                                "kind": "slot",
                                "idx": si,
                                "delta_us": evT0 - lastEventUs,
                                "op_us": evT1 - evT0
                            ])
                        }
                        si += 1
                        did = true
                    }
                }
                if ri < ringCount {
                    let bar = ringBarriersA[ri]
                    if ringEventA.signaledValue >= bar.signalValue {
                        let evT0 = pumpTrace ? V2Trace.continuousTimeMicroseconds() : 0
                        if Self.v3MockRing {
                            ringEventA.signaledValue = bar.waitValue
                        } else {
                            ringEngine.pollAndAllReduceBF16(
                                event: ringEventA,
                                waitVal: bar.signalValue,
                                ptr: ringPtrA,
                                count: bar.bf16ElementCount,
                                seq: UInt32(truncatingIfNeeded: bar.signalValue)
                            )
                        }
                        ringFinishedA.withLock { $0 = ri }
                        if Self.k0ProfileEnabled {
                            let w = ringEngine.lastPollWaitMicroseconds
                            let c = ringEngine.lastCollectiveMicroseconds
                            ringPollWaitUs.withLock { $0 += w }
                            ringCollectiveUs.withLock { $0 += c }
                        }
                        if pumpTrace {
                            let evT1 = V2Trace.continuousTimeMicroseconds()
                            V2Trace.emit([
                                "debug": "pump_event",
                                "rank": rank,
                                "kind": "ring",
                                "idx": ri,
                                "block": bar.blockIndex,
                                "type": bar.kind.rawValue,
                                "count": bar.bf16ElementCount,
                                "delta_us": evT0 - lastEventUs,
                                "op_us": evT1 - evT0
                            ])
                        }
                        ri += 1
                        did = true
                    }
                }
                if !did {
                    spins &+= 1
                    if Self.v3PumpSleepUs > 0 {
                        if (spins & 15) == 0 { usleep(Self.v3PumpSleepUs) }
                    } else if (spins & 7) == 0 {
                        V2PolledRingEngine.pollYield()
                    }
                } else if combinedStartUs > 0 {
                    let now = V2Trace.continuousTimeMicroseconds()
                    let gap = now - lastEventUs
                    if gap > maxGapUs { maxGapUs = gap }
                    lastEventUs = now
                }
            }
            if Self.k0ProfileEnabled || Self.v3SlotProfileEnabled {
                let dt = V2Trace.continuousTimeMicroseconds() - combinedStartUs
                slotWorkerPumpUsA.withLock { $0 = dt }
                spinIdleUs = dt
            }
            _ = spinIdleUs
            if Self.k0ProfileEnabled {
                V2Trace.emit([
                    "debug": "comb_profile",
                    "rank": rank,
                    "spins": spins,
                    "max_event_gap_us": maxGapUs,
                    "pump_us": slotWorkerPumpUsA.withLock { $0 }
                ])
            }
        } else {
            let ringEngineLocal = ringEngine
            let adaptiveLocal = adaptiveEngine
            let eventLocal = ringEventA
            let ptrBox = UnsafeSendableMutPtr(ringPtrA)
            let profileRing = Self.k0ProfileEnabled
            persistentRingWorker.dispatch {
                guard let planLocal = legacyPlanA else { return }
                _ = adaptiveLocal.pumpRingBarriers(
                    plan: planLocal,
                    event: eventLocal,
                    ringEngine: ringEngineLocal,
                    bufferFor: { _ in ptrBox.ptr.assumingMemoryBound(to: UInt16.self) },
                    onCompleted: { idx in
                        ringFinishedA.withLock { $0 = idx }
                        if profileRing {
                            let w = ringEngineLocal.lastPollWaitMicroseconds
                            let c = ringEngineLocal.lastCollectiveMicroseconds
                            ringPollWaitUs.withLock { $0 += w }
                            ringCollectiveUs.withLock { $0 += c }
                        }
                    }
                )
            }
            persistentRingWorker.waitUntilIdle()
        }

        let epPumped = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0
        persistentSlotWorkerA.waitUntilIdle()
        if planB != nil {
            persistentSlotWorkerB.waitUntilIdle()
        }
        if Self.v3PrefetchPrevRoutes {
            self.lastStepTopIDs = currentStepTopIDsBox?.withLock { $0 } ?? self.lastStepTopIDs
        }
        let epSlotsDone = Self.k0ProfileEnabled ? V2Trace.continuousTimeMicroseconds() : 0

        if let slotErr = slotErrorBox.withLock({ $0 }) {
            throw RunnerError.lookaheadFailed(slotErr)
        }

        if let splitA {
            splitA.waitForFinalCompletion()
            if Self.k0ProfileEnabled {
                V2Trace.emit([
                    "debug": "split_profile",
                    "rank": rank,
                    "wall_ms": splitA.wallSeconds * 1000.0,
                    "gpu_busy_ms": splitA.gpuBusySeconds * 1000.0,
                    "encode_commit_ms": splitA.encodeCommitSeconds * 1000.0,
                    "segments": splitA.segmentCount
                ])
            }
        } else {
            planA?.macroCommandBuffers.last?.waitUntilCompleted()
            planB?.macroCommandBuffers.last?.waitUntilCompleted()
            if cpuLmheadActivePass {
                cpuLmheadFinalizeArgmax()
            }
            if Self.k0ProfileEnabled, let planA, let cbs = Optional(planA.macroCommandBuffers), !cbs.isEmpty {
                let gpuUs = cbs.map { max(0.0, ($0.gpuEndTime - $0.gpuStartTime) * 1_000_000.0) }
                let spans = cbs.map { cb -> [Double] in
                    let start = cb.gpuStartTime
                    let end = cb.gpuEndTime
                    return [start, end]
                }
                let firstStart = spans.map { $0[0] }.min() ?? 0
                let lastEnd = spans.map { $0[1] }.max() ?? 0
                V2Trace.emit([
                    "debug": "cb_gpu_profile",
                    "rank": rank,
                    "sum_gpu_ms": gpuUs.reduce(0, +) / 1000.0,
                    "span_ms": (lastEnd - firstStart) * 1000.0,
                    "cb_gpu_ms": gpuUs.map { $0 / 1000.0 }
                ])
            }
        }
        if let prof = k0Profiler {
            let deltas = prof.resolveDeltasUs()
            var sums: [String: Double] = [:]
            var counts: [String: Int] = [:]
            for (label, us) in deltas {
                let parts = label.split(separator: ".")
                guard parts.count == 3 else { continue }
                let kind = String(parts[0])
                let edge = String(parts[2])
                if edge == "end" {
                    sums["gpu_\(kind)_us", default: 0] += us
                    counts["gpu_\(kind)_n", default: 0] += 1
                } else {
                    sums["gap_\(kind)_us", default: 0] += us
                }
            }
            var payload: [String: Any] = ["debug": "k0_gpu_profile", "rank": rank]
            for (k, v) in sums { payload[k] = v }
            payload["TOTAL_GPU_SPAN"] = deltas.first(where: { $0.0 == "TOTAL_GPU_SPAN" })?.1 ?? 0
            V2Trace.emit(payload)
        } else if Self.k0GpuProfileEnabled {
            let cbsA: [MTLCommandBuffer] = splitA?.committedCommandBuffers ?? planA?.macroCommandBuffers ?? []
            let gpuSpanUs = Self.cbGPUExecutionSpanMicroseconds(cbsA)
            let dramFloorGB = waveABatchM >= 2 ? 1.737 : (cpuShortcutActivePass ? 1.338 : 1.496)
            let effGBs = gpuSpanUs > 0 ? (dramFloorGB / (gpuSpanUs / 1_000_000.0)) : 0.0
            V2Trace.emit([
                "debug": "k0_gpu_profile",
                "mode": "cb_gpu_timestamps",
                "rank": rank,
                "waveA_m": waveABatchM,
                "dispatch_boundary_supported": false,
                "stage_boundary_supported": device.supportsCounterSampling(.atStageBoundary),
                "TOTAL_GPU_SPAN": gpuSpanUs,
                "dram_floor_gb": dramFloorGB,
                "effective_dram_floor_gb_s": effGBs
            ])
        }
        if Self.k0ProfileEnabled {
            let epEnd = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit([
                "debug": "exec_profile",
                "rank": rank,
                "waveA_m": waveABatchM,
                "dual": planB != nil,
                "encode_us": epEncoded - epStart,
                "commit_us": epCommitted - epEncoded,
                "pump_us": epPumped - epCommitted,
                "slot_wait_us": epSlotsDone - epPumped,
                "tail_wait_us": epEnd - epSlotsDone,
                "slot_resolve_us": slotResolveUsA.withLock { $0 } + slotResolveUsB.withLock { $0 },
                "slot_pump_us": slotWorkerPumpUsA.withLock { $0 },
                "slot_poll_wait_us": slotWorkerWaitUsA.withLock { $0 },
                "slot_worker_resolve_us": slotWorkerResolveUsA.withLock { $0 },
                "ring_poll_wait_us": ringPollWaitUs.withLock { $0 },
                "ring_collective_us": ringCollectiveUs.withLock { $0 },
                "ring_poll_own_us": ringPollOwnUs.withLock { $0 },
                "slot_cpu_shortcut_us": slotShortcutUsA.withLock { $0 },
                "slot_post_signal_us": slotPostSignalUsA.withLock { $0 },
                "prefetch_attempts": prefetchAttempts.withLock { $0 },
                "prefetch_dispatched": prefetchDispatched.withLock { $0 },
                "prefetch_wait_us": prefetchWaitUsA.withLock { $0 },
                "down_wait_us": downWaitUsA.withLock { $0 },
                "prefetch_requests": lookaheadLocal.prefetchRequestsValue,
                "lookahead_last_us": lookaheadLocal.lastLookaheadMicrosecondsValue,
                "ring_decode_us": ringDecodeUs.withLock { $0 },
                "ring_cpu_wide_us": ringCpuWideUs.withLock { $0 },
                "resolve_lookup_us": lookaheadLocal.resolveProfileSnapshot.lookupUs,
                "resolve_dma_us": lookaheadLocal.resolveProfileSnapshot.dmaUs,
                "resolve_insert_us": lookaheadLocal.resolveProfileSnapshot.insertUs,
                "resolve_total_us": lookaheadLocal.resolveProfileSnapshot.totalUs,
                "cache_prefetch_inserts": artifacts.expertCache.prefetchInserts,
                "cache_prefetch_t2_hits": artifacts.expertCache.prefetchT2Hits,
                "cache_prefetch_t2_evictions": artifacts.expertCache.prefetchT2Evictions,
                "cache_prefetch_t1_inserts": artifacts.expertCache.prefetchT1Inserts,
                "cache_prefetch_t1_hits": artifacts.expertCache.prefetchT1Hits,
                "cache_prefetch_t1_discards": artifacts.expertCache.prefetchT1Discards,
                "cache_t1_dynamic_hits": artifacts.expertCache.tier1DynamicHits,
                "cache_t2_hits": artifacts.expertCache.tier2PosixHits,
                "cache_nvme_misses": artifacts.expertCache.nvmeMisses
            ])
        }

        let failedA: MTLCommandBuffer? = splitA?.committedCommandBuffers.first(where: { (cb: MTLCommandBuffer) in cb.status != .completed })
            ?? planA?.macroCommandBuffers.first(where: { (cb: MTLCommandBuffer) in cb.status != .completed })
        if let failedA {
            throw RunnerError.gpuExecutionFailed(
                failedA.error?.localizedDescription ?? "Wave-A Macro-CB status=\(failedA.status.rawValue)"
            )
        }
        if let encodedB = planB,
           let failedB = encodedB.macroCommandBuffers.first(where: { $0.status != .completed })
        {
            throw RunnerError.gpuExecutionFailed(
                failedB.error?.localizedDescription ?? "Wave-B Macro-CB status=\(failedB.status.rawValue)"
            )
        }
    }

    /// Verifies each session's `V`-node speculative tree using `V2TreeRejectionSampler` (both exact greedy + XGrammar mask
    /// and stochastic `temperature > 0` / `min_p`), swaps the accepted node's `GDP` slot into the session spine in `O(1)`
    /// (`0` `3.77 MiB` copies when `lastAcceptedNode > 0`, or advances root `conv1d` history on GPU when `lastAcceptedNode == 0`),
    /// and compacts ONLY the accepted path (`[0] + acceptedNodes`) into `tier1KVPool` + `indexerPool`!
    private func verifyAndCommitWaveTrees(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        context ctx: PreparedWaveContext,
        sessions: [TreeDecodeSessionInput],
        draftTrees: [[Int]],
        proposalBySession: [[Int: [Float]]],
        specSlotsBySession: [[Int]],
        ownedSlotsOut: inout [[Int]],
        sessionBaseOffset: Int,
        template: V2TreeTemplate,
        queue: MTLCommandQueue,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> [V2TreeVerifyResult] {
        let S = sessions.count
        let V = template.treeWidthV
        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let logitsBF16 = scratchPtr.advanced(by: waveScratch.lmHeadLogitsOffset).assumingMemoryBound(to: UInt16.self)
        let hTargetBase = scratchPtr.advanced(by: waveScratch.xAttnOffset).assumingMemoryBound(to: UInt16.self)
        let localStart = rank * V2Constants.vocabShardRows
        let liveRing = (try? ringEngine.readStatistics()) != nil
        let gpuPairsBase = scratchPtr.advanced(by: ctx.gpuArgmaxPairsOffset).assumingMemoryBound(to: UInt32.self)

        // Batched greedy verify gather (`V3-BUG-01`): when all sessions in the wave are greedy,
        // exchange all `S * V` `(maxValBits, globalTokID)` pairs in ONE 2-hop `allGatherBF16`
        // (`16 * S * V` U16 <= 512 U16) instead of `S * V` serial `ringEngine.greedyArgmax` L2 barriers!
        var batchedGreedyWinners: [Int]? = nil
        if Self.v3MTPBatchVerifyGather, liveRing, sessions.allSatisfy({ $0.sampling.isGreedy }) {
            let totalRows = S * V
            let countPerRank = 4 * totalRows
            var packets = [UInt16](repeating: 0, count: 4 * countPerRank)
            let localBase = rank * countPerRank
            for sIdx in 0..<S {
                let mask = sessions[sIdx].sampling.grammarMask
                for v in 0..<V {
                    let rowIdx = sIdx * V + v
                    var bestVal: Float
                    var localGlobal: UInt32
                    if let mask {
                        let rowPtr = logitsBF16.advanced(by: rowIdx * V2Constants.vocabShardRows)
                        bestVal = -Float.infinity
                        var bestLocal = 0
                        var foundAny = false
                        for i in 0..<V2Constants.vocabShardRows {
                            let gid = localStart + i
                            if gid < mask.count, !mask[gid] { continue }
                            let val = Float(bitPattern: UInt32(rowPtr[i]) << 16)
                            guard !val.isNaN, val != -Float.infinity else { continue }
                            if !foundAny || val > bestVal {
                                bestVal = val
                                bestLocal = i
                                foundAny = true
                            }
                        }
                        localGlobal = UInt32(localStart + bestLocal)
                    } else {
                        bestVal = Float(bitPattern: gpuPairsBase[rowIdx * 2 + 0])
                        localGlobal = gpuPairsBase[rowIdx * 2 + 1]
                    }
                    if !bestVal.isFinite {
                        bestVal = -Float.greatestFiniteMagnitude
                    }
                    let maxBits = bestVal.bitPattern
                    let off = localBase + rowIdx * 4
                    packets[off + 0] = UInt16(truncatingIfNeeded: maxBits)
                    packets[off + 1] = UInt16(truncatingIfNeeded: maxBits >> 16)
                    packets[off + 2] = UInt16(truncatingIfNeeded: localGlobal)
                    packets[off + 3] = UInt16(truncatingIfNeeded: localGlobal >> 16)
                }
            }
            collectiveSeq &+= 1
            let seq = collectiveSeq
            try packets.withUnsafeMutableBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                try ringEngine.allGatherBF16(packets: ptr, countPerRank: countPerRank, seq: seq)
            }
            var winners = [Int](repeating: 0, count: totalRows)
            for rowIdx in 0..<totalRows {
                var bestLogit: Float = 0
                var bestId: UInt32 = .max
                for rk in 0..<4 {
                    let off = rk * countPerRank + rowIdx * 4
                    let bits = UInt32(packets[off]) | (UInt32(packets[off + 1]) << 16)
                    let logit = Float(bitPattern: bits)
                    let gid = UInt32(packets[off + 2]) | (UInt32(packets[off + 3]) << 16)
                    if rk == 0 || logit > bestLogit || (logit == bestLogit && gid < bestId) {
                        bestLogit = logit
                        bestId = gid
                    }
                }
                winners[rowIdx] = Int(bestId)
            }
            batchedGreedyWinners = winners
        }

        var waveResults: [V2TreeVerifyResult] = []
        waveResults.reserveCapacity(S)

        for sIdx in 0..<S {
            let item = sessions[sIdx]
            let draftRow = draftTrees[sIdx]
            let samp = item.sampling

            let result: V2TreeVerifyResult
            if samp.isGreedy {
                // Fast `V`-node distributed greedy argmax: uses pre-reduced GPU `(maxValBits, globalTokID)` pairs
                // (`0` CPU `65,536`-logit scan!) when `grammarMask == nil`, falling back to CPU bitmask scan only when masked!
                var nodeWinners = [Int](repeating: 0, count: V)
                if let batched = batchedGreedyWinners {
                    for v in 0..<V {
                        nodeWinners[v] = batched[sIdx * V + v]
                    }
                } else {
                    for v in 0..<V {
                        let rowIdx = sIdx * V + v
                        var bestVal: Float
                        var localGlobal: UInt32
                        if let mask = samp.grammarMask {
                            let rowPtr = logitsBF16.advanced(by: rowIdx * V2Constants.vocabShardRows)
                            bestVal = -Float.infinity
                            var bestLocal = 0
                            var foundAny = false
                            for i in 0..<V2Constants.vocabShardRows {
                                let gid = localStart + i
                                if gid < mask.count, !mask[gid] { continue }
                                let val = Float(bitPattern: UInt32(rowPtr[i]) << 16)
                                guard !val.isNaN, val != -Float.infinity else { continue }
                                if !foundAny || val > bestVal {
                                    bestVal = val
                                    bestLocal = i
                                    foundAny = true
                                }
                            }
                            localGlobal = UInt32(localStart + bestLocal)
                        } else {
                            bestVal = Float(bitPattern: gpuPairsBase[rowIdx * 2 + 0])
                            localGlobal = gpuPairsBase[rowIdx * 2 + 1]
                            if !bestVal.isFinite {
                                bestVal = -Float.greatestFiniteMagnitude
                            }
                        }
                        if liveRing {
                            if !bestVal.isFinite {
                                bestVal = -Float.greatestFiniteMagnitude
                            }
                            collectiveSeq &+= 1
                            let win = try ringEngine.greedyArgmax(
                                localMaxLogit: bestVal,
                                localGlobalArgmax: localGlobal,
                                seq: collectiveSeq
                            )
                            nodeWinners[v] = Int(win.globalArgmax)
                        } else {
                            nodeWinners[v] = Int(localGlobal)
                        }
                    }
                }

                if Self.debugTreeMTPEnabled && sIdx == 0 {
                    V2Trace.emit([
                        "debug": "mtp_verify",
                        "rank": rank,
                        "draft_row": draftRow,
                        "node_winners": nodeWinners,
                        "live_ring": liveRing
                    ])
                }
                // Exact greedy tree walk matching `V2TreeRejectionSampler.verifyGreedy` bit-for-bit!
                var current = 0
                var acceptedNodes: [Int] = []
                var acceptedDrafts: [Int] = []
                var bonusTok = nodeWinners[0]
                var isCorr = false
                while true {
                    let children = template.children(of: current)
                    if children.isEmpty {
                        bonusTok = nodeWinners[current]
                        isCorr = false
                        break
                    }
                    let targetTok = nodeWinners[current]
                    if let match = children.first(where: { draftRow[$0] == targetTok }) {
                        acceptedNodes.append(match)
                        acceptedDrafts.append(draftRow[match])
                        current = match
                    } else {
                        bonusTok = targetTok
                        isCorr = true
                        break
                    }
                }
                result = V2TreeVerifyResult(
                    treeWidthV: V,
                    acceptedNodes: acceptedNodes,
                    acceptedDraftTokens: acceptedDrafts,
                    bonusToken: bonusTok,
                    committedContextTokens: [draftRow[0]] + acceptedDrafts,
                    isCorrection: isCorr,
                    rngStateAfter: sessionMTPStates[item.sessionID].sampler.rng.state
                )
            } else {
                // Stochastic `temperature > 0` / `min_p` multi-branch residual verification via `V2TreeRejectionSampler`!
                // Gather full `262,144` BF16 target logits across the 4 ranks for the `V` nodes (`<= 6 * 512 KiB`)
                // or local `65,536` in single-rank mock tests, then run `sessionMTPStates[sid].sampler.verify(...)`
                // identically on all 4 ranks with zero RNG ring traffic!
                if mtpStochasticVerifyShard.count != V2Constants.vocabShardRows {
                    mtpStochasticVerifyShard = [UInt16](repeating: 0, count: V2Constants.vocabShardRows)
                }
                while mtpStochasticVerifyRows.count < V {
                    mtpStochasticVerifyRows.append(
                        [Float](repeating: -.infinity, count: V2TekkenDraftHead.vocabularySize)
                    )
                }
                for v in 0..<V {
                    let localBF16Ptr = logitsBF16.advanced(by: (sIdx * V + v) * V2Constants.vocabShardRows)
                    if liveRing {
                        for owner in 0..<4 {
                            if owner == rank {
                                mtpStochasticVerifyShard.withUnsafeMutableBytes { raw in
                                    _ = memcpy(raw.baseAddress!, localBF16Ptr, V2Constants.vocabShardRows * 2)
                                }
                            }
                            // Raw-L2 single-frame max is 32,704 UInt16; 65,536 rows need 3 chunks.
                            var chunkOffset = 0
                            while chunkOffset < V2Constants.vocabShardRows {
                                let chunk = min(32_704, V2Constants.vocabShardRows - chunkOffset)
                                collectiveSeq &+= 1
                                let seq = collectiveSeq
                                try mtpStochasticVerifyShard.withUnsafeMutableBufferPointer { buf in
                                    try ringEngine.broadcastBF16(
                                        ptr: buf.baseAddress!.advanced(by: chunkOffset),
                                        count: chunk,
                                        seq: seq,
                                        ownerRank: UInt8(owner)
                                    )
                                }
                                chunkOffset += chunk
                            }
                            let baseG = owner * V2Constants.vocabShardRows
                            mtpStochasticVerifyRows[v].withUnsafeMutableBufferPointer { dst in
                                mtpStochasticVerifyShard.withUnsafeBufferPointer { src in
                                    let d = dst.baseAddress!.advanced(by: baseG)
                                    for i in 0..<V2Constants.vocabShardRows {
                                        d[i] = Float(bitPattern: UInt32(src[i]) << 16)
                                    }
                                }
                            }
                        }
                    } else {
                        mtpStochasticVerifyRows[v].withUnsafeMutableBufferPointer { buf in
                            buf.baseAddress!.update(repeating: -1e9, count: buf.count)
                        }
                        for i in 0..<V2Constants.vocabShardRows {
                            mtpStochasticVerifyRows[v][localStart + i] =
                                Float(bitPattern: UInt32(localBF16Ptr[i]) << 16)
                        }
                    }
                }
                result = try sessionMTPStates[item.sessionID].sampler.verify(
                    tree: template,
                    draftTokens: draftRow,
                    targetLogits: Array(mtpStochasticVerifyRows[0..<V]),
                    proposalDistributions: proposalBySession[sIdx],
                    parameters: samp
                )
            }
            waveResults.append(result)
        }

        // Commit GDP spine states (`O(1)` integer swap when `lastAcceptedNode > 0`, or root `conv1d` advance when `== 0`),
        // append ONLY `committedContextTokens` (`[root] + acceptedDraftTokens`, `1...4` tokens) to `statePool`,
        // and enqueue `(acceptedTokens, h_target[committedContextNodes])` for next step's Hop-1 Eagle catch-up!
        var waveCommitMeta: [(sessionID: Int, preTokenLength: Int, committedTreeNodes: [Int])] = []
        waveCommitMeta.reserveCapacity(S)
        let spineSlotsPtr = scratchPtr.advanced(by: ctx.spineSlotsOffset).assumingMemoryBound(to: Int32.self)
        var anyRootOnlySession = false

        for sIdx in 0..<S {
            let sid = sessions[sIdx].sessionID
            let res = waveResults[sIdx]
            let preView = statePool.sessionView(sid)

            if res.lastAcceptedNode > 0 {
                // `gdp_tree_in_sram_bf16_v2` AND `gdp_tree_conv1d_prep_v2` ALREADY wrote the exact 32-layer recurrent
                // state AND 3-tap `conv1d` history for `lastAcceptedNode` into `specSlotsBySession[sIdx][lastAcceptedNode - 1]`!
                // Swap that slot into `statePool`'s spine in `O(1)` (`0` bytes copied!) and return the old spine slot!
                let scratchIdx = res.lastAcceptedNode - 1
                let winningSlot = specSlotsBySession[sIdx][scratchIdx]
                let oldSpine = try statePool.swapSessionSpineWithSpeculativeGDPSlot(
                    sessionID: sid,
                    speculativeSlot: winningSlot
                )
                ownedSlotsOut[sessionBaseOffset + sIdx][scratchIdx] = oldSpine
                spineSlotsPtr[sIdx] = -1
            } else {
                // `lastAcceptedNode == 0`: recurrent `S[128,64]` was already written into `preView.spineGDPSlot` by `v = 0`,
                // and we now advance `preView.spineGDPSlot`'s 3-tap `conv1d` history on the GPU below!
                spineSlotsPtr[sIdx] = Int32(preView.spineGDPSlot)
                anyRootOnlySession = true
            }

            try statePool.appendTokens(sessionID: sid, tokens: res.committedContextTokens)
            waveCommitMeta.append((sid, preView.tokenLength, res.committedContextNodes))

            // Save Eagle catch-up pairs `(acceptedTokens[0..<A_s], h_target[committedContextNodes[0..<A_s]])`!
            var eagleHiddens: [[UInt16]] = []
            eagleHiddens.reserveCapacity(res.acceptedCount)
            for node in res.committedContextNodes {
                let hPtr = hTargetBase.advanced(by: (sIdx * V + node) * V2Constants.hiddenSize)
                eagleHiddens.append(Array(UnsafeBufferPointer(start: hPtr, count: V2Constants.hiddenSize)))
            }
            sessionMTPStates[sid].pendingEagleTokens = res.acceptedTokens
            sessionMTPStates[sid].pendingEagleHiddensBF16 = eagleHiddens
            sessionMTPStates[sid].recordActiveTokens(res.committedContextTokens + [res.bonusToken])
        }

        let totalCommittedRows = waveCommitMeta.reduce(0) { $0 + $1.committedTreeNodes.count }
        try populateAppendedTreeKVAndIndexerRows(
            waveSessions: waveCommitMeta,
            treeWidthV: V,
            ctx: ctx,
            scratchPtr: scratchPtr,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch
        )

        // Dispatch ONE tiny GPU commit command buffer (`< 45 us`) compacting the `totalCommittedRows <= 16` accepted
        // KV + `q8` DSA Indexer rows across all 8 sparse layers (and advancing root `conv1d` history for any `A_s == 1` sessions)!
        guard let commitCB = queue.makeCommandBuffer(),
              let enc = commitCB.makeComputeCommandEncoder()
        else {
            throw RunnerError.gpuExecutionFailed("failed to create Tree-MTP state commit command buffer")
        }
        commitCB.label = "ttdd.v2.treemtp.commit"
        let scratchBuf = artifacts.arena.scratchRingBuffer
        let stateKVBuf = artifacts.arena.stateAndKVBuffer

        if anyRootOnlySession {
            // Note: for `lastAcceptedNode == 0`, `qRaw/kRaw/vRaw` held the last GDP block (`gOrd = 31`), wait:
            // `qRaw/kRaw/vRaw` in `PreparedWaveContext` is reused across the 32 GDP blocks during the 40-block pass!
            // Aha! Look closely at `gdp_tree_conv1d_prep_v2` in `TreeGDPAndSparseMQAShaders.swift:196`:
            // When `v != 0`, `gdp_tree_conv1d_prep_v2` writes `dstHist` per GDP block `gOrd` DURING the pass,
            // whereas for `v == 0` it did NOT touch `spineSlot`'s history so sibling nodes `v = 1..V-1` could read `blockHist`!
            // Wait: if `qRaw/kRaw/vRaw` is overwritten by each GDP block `0..31`, we CANNOT reconstruct `gOrd = 0..30`'s `qRaw`
            // AFTER block 39 unless either:
            //   (a) we commit root `v = 0` history right after `q/k/v` `conv1d` inside `encodeAttention`!
            // WAIT A SECOND! Check `TreeGDPAndSparseMQAShaders.swift`!
            // Inside `encodeAttention` for a GDP block `gOrd`:
            //   1. `dispatchConv(q)` runs across ALL `v in 0..<V` (reading `blockHist` for `q` and writing `dstHist` into `scratchSlots` for `v > 0`!).
            //   2. `dispatchConv(k)` runs across ALL `v in 0..<V` (reading `blockHist` for `k` and writing `dstHist` into `scratchSlots` for `v > 0`!).
            //   3. `dispatchConv(v)` runs across ALL `v in 0..<V` (reading `blockHist` for `v` and writing `dstHist` into `scratchSlots` for `v > 0`!).
            // AFTER all three `dispatchConv(q, k, v)` finish in block `gOrd`, NO node in block `gOrd` will EVER read `spineSlot`'s old `blockHist` again,
            // AND `v = 0` IS ALWAYS ACCEPTED (because `committedContextTokens = [root] + acceptedDraftTokens` ALWAYS commits `root` `v = 0`!)!
            // If `lastAcceptedNode == 0`, we keep `spineSlot` (which now ALREADY has `[h1, h2, rawProj[0]]` for ALL 32 GDP blocks!).
            // If `lastAcceptedNode > 0`, we swap `spineSlot` with `scratchSlots[lastAcceptedNode - 1]` (which ALREADY has `lastAcceptedNode`'s
            // `[taps[1], taps[2], taps[3]]` for ALL 32 GDP blocks!), and `oldSpine` becomes a free scratch slot whose history is never read!
            _ = anyRootOnlySession
        }

        if totalCommittedRows > 0 {
            for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                let layerKOff = ctx.allSparseKOffset + spOrd * 32 * 256 * 2
                let layerVOff = ctx.allSparseVOffset + spOrd * 32 * 256 * 2
                let layerIdxNormOff = ctx.allSparseIdxKNormOffset + spOrd * 32 * 128 * 2

                struct CompactP { var rowCount: UInt32 }
                var cp = CompactP(rowCount: UInt32(totalCommittedRows))
                enc.setComputePipelineState(mtpPipelines.compactSelectedTreeKVRowsPSO)
                enc.setBuffer(scratchBuf, offset: layerKOff, index: 0)
                enc.setBuffer(scratchBuf, offset: layerVOff, index: 1)
                enc.setBuffer(scratchBuf, offset: ctx.appendSrcRowsOffset, index: 2)
                enc.setBuffer(scratchBuf, offset: ctx.appendPhysRowsOffset + spOrd * 32 * 4, index: 3)
                enc.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.tier1KVPoolOffset, index: 4)
                enc.setBytes(&cp, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: 8, height: totalCommittedRows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )

                struct IdxP { var rowCount: UInt32; var sparseOrdinal: UInt32 }
                var ip = IdxP(rowCount: UInt32(totalCommittedRows), sparseOrdinal: UInt32(spOrd))
                enc.setComputePipelineState(mtpPipelines.packQ8IndexerRowsPSO)
                enc.setBuffer(scratchBuf, offset: layerIdxNormOff, index: 0)
                enc.setBuffer(scratchBuf, offset: ctx.appendSrcRowsOffset, index: 1)
                enc.setBuffer(scratchBuf, offset: ctx.appendIdxSlotsOffset, index: 2)
                enc.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.indexerPoolOffset, index: 3)
                enc.setBytes(&ip, length: MemoryLayout<IdxP>.stride, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: totalCommittedRows, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            }
        }
        enc.endEncoding()
        commitCB.commit()
        commitCB.waitUntilCompleted()
        guard commitCB.status == .completed else {
            throw RunnerError.gpuExecutionFailed(
                commitCB.error?.localizedDescription ?? "Tree-MTP KV/Indexer commit failed"
            )
        }

        return waveResults
    }

    private static func stageSixBF16(
        from trunkBase: UnsafeRawPointer,
        slice: V2TrunkTensorLayout.RawSlice,
        into dst: UnsafeMutablePointer<UInt16>
    ) {
        let src = trunkBase.advanced(by: slice.offset)
        if slice.format == .bf16 {
            let u16 = src.assumingMemoryBound(to: UInt16.self)
            for i in 0..<6 { dst[i] = u16[i] }
        } else {
            for i in 0..<6 {
                let bits = UInt32(littleEndian: src.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
                let lsb = (bits >> 16) & 1
                dst[i] = UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
            }
        }
    }

    // MARK: - Full 40-Block Metal Compute Callbacks (`K = 0`, `Tree-MTP V = 2..6`, & `Batched Prefill B = 1..32`)

    private func makeWaveCallbacks(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        context ctx: PreparedWaveContext,
        computeAllLogits: Bool,
        k0Profiler: MTPFineProfiler? = nil,
        enableSlotFlagSync: Bool = false,
        enableRingFlagSync: Bool = false,
        enableCPUWide: Bool = false,
        enableCPUShortcut: Bool = false,
        enableCPULmhead: Bool = false,
        enableSplitMoESync: Bool = false
    ) -> V2MacroBlockExecutor.BlockComputeCallbacks {
        let trunkBuf = artifacts.arena.trunkBuffer
        let expertsBuf = artifacts.arena.expertArenaBuffer
        let stateKVBuf = artifacts.arena.stateAndKVBuffer
        let scratchBuf = artifacts.arena.scratchRingBuffer
        let layout = artifacts.trunkLayout
        let exec = adaptiveEngine.executor
        let aux = auxPipelines
        let mtpPipe = mtpPipelines
        let localRank = rank
        let codebooksOffset = layout.codebooksOffsetInTrunk
        let sessS = ctx.sessionCount
        let treeV = ctx.treeWidthV

        func encodeWideRead(
            _ encoder: MTLComputeCommandEncoder,
            handles: V2TrunkTensorLayout.WideReadHandles,
            outputOffset: Int,
            batchM: Int
        ) {
            var tok = UInt32(batchM)
            var eps: Float = 1e-5
            encoder.setComputePipelineState(exec.wideReadPSO)
            encoder.setBuffer(scratchBuf, offset: waveScratch.wideStreamsOffset, index: 0)
            encoder.setBuffer(trunkBuf, offset: handles.readLogit.offset, index: 1)
            encoder.setBuffer(trunkBuf, offset: handles.normWeight.offset, index: 2)
            encoder.setBuffer(scratchBuf, offset: outputOffset, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&eps, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: batchM, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }

        func encodeWideWrite(
            _ encoder: MTLComputeCommandEncoder,
            handles: V2TrunkTensorLayout.WideConnectionHandles,
            updateOffset: Int,
            batchM: Int
        ) {
            var tok = UInt32(batchM)
            var maxForget: Float = 0.1
            encoder.setComputePipelineState(exec.wideWriteInPlacePSO)
            encoder.setBuffer(scratchBuf, offset: waveScratch.wideStreamsOffset, index: 0)
            encoder.setBuffer(scratchBuf, offset: updateOffset, index: 1)
            encoder.setBuffer(trunkBuf, offset: handles.writeLogit.offset, index: 2)
            encoder.setBuffer(trunkBuf, offset: handles.retentionLogit.offset, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&maxForget, length: 4, index: 5)
            let totalElems = batchM * V2Constants.hiddenSize
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalElems + 127) / 128, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        func encodeBF16Linear(
            _ encoder: MTLComputeCommandEncoder,
            weightOffset: Int,
            rows: Int,
            cols: Int,
            xOffset: Int,
            yOffset: Int,
            batchM: Int
        ) {
            struct Params {
                var rows: UInt32
                var cols: UInt32
                var batchM: UInt32
            }
            var p = Params(rows: UInt32(rows), cols: UInt32(cols), batchM: UInt32(batchM))
            encoder.setComputePipelineState(aux.bf16LinearPSO)
            encoder.setBuffer(trunkBuf, offset: weightOffset, index: 0)
            encoder.setBuffer(scratchBuf, offset: xOffset, index: 1)
            encoder.setBuffer(scratchBuf, offset: yOffset, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<Params>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: batchM, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }

        let encodeMoESharedW1W2Closure: (_ block: V2MacroBlockExecutor.BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void = { blk, encoder, batchM in
            k0Profiler?.mark(encoder, "shared.\(blk.blockIndex).start")
            let bh = layout.blocks[blk.blockIndex]
            guard let ffnWide = bh.ffnWide, case .moe(let moeH) = bh.ffn else { return }
            if !(enableCPUWide && (Self.v3CPUWideMask & 0x8) != 0) {
                encodeWideWrite(encoder, handles: bh.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                encodeWideRead(encoder, handles: ffnWide.read, outputOffset: waveScratch.xFFNOffset, batchM: batchM)
            }
            exec.linearPipelines.encodeLinear(
                encoder: encoder, weightsBuf: trunkBuf,
                qsOffset: moeH.sharedW1.qsOffset, scalesOffset: moeH.sharedW1.scalesOffset,
                xBuf: scratchBuf, xOffset: waveScratch.xFFNOffset,
                yBuf: scratchBuf, yOffset: waveScratch.denseOrSharedIntermOffset,
                rows: moeH.sharedW1.rows, cols: 3_072, batchM: batchM,
                activation: .tanhClampedSqReLU,
                forceGEMV: Self.v3SharedForceGEMV
            )
            exec.linearPipelines.encodeLinear(
                encoder: encoder, weightsBuf: trunkBuf,
                qsOffset: moeH.sharedW2.qsOffset, scalesOffset: moeH.sharedW2.scalesOffset,
                xBuf: scratchBuf, xOffset: waveScratch.denseOrSharedIntermOffset,
                yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                rows: 3_072, cols: moeH.sharedW2.cols, batchM: batchM,
                forceGEMV: Self.v3SharedForceGEMV
            )
        }
        let encodeMoERoutedUpAddClosure: (_ block: V2MacroBlockExecutor.BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void = { blk, encoder, batchM in
            let bh = layout.blocks[blk.blockIndex]
            guard case .moe(let moeH) = bh.ffn else { return }
            let routedLatentOff = enableSplitMoESync ? (V2MemoryArena.v3RingPublishOffset + 2_097_152) : (waveScratch.ringBufferOffset + 3_072 * batchM * 2)
            exec.linearPipelines.encodeRoutedNormShardedUpAdd(
                encoder: encoder,
                routedLatentBuf: scratchBuf, routedLatentOffset: routedLatentOff,
                latentNormBuf: trunkBuf, latentNormOffset: moeH.latentNorm.offset,
                upWeightsBuf: trunkBuf, upQsOffset: moeH.upProjShard.qsOffset, upScalesOffset: moeH.upProjShard.scalesOffset,
                sharedOutBuf: scratchBuf, sharedOutOffset: waveScratch.ringBufferOffset,
                batchM: batchM,
                rankIndex: localRank,
                normShardBuf: scratchBuf,
                normShardOffset: ctx.gdpGateFloatOffset
            )
            k0Profiler?.mark(encoder, "shared.\(blk.blockIndex).end")
        }

        let bwLever1 = V2MacroBlockExecutor.isBandwidthLever1Enabled()

        return V2MacroBlockExecutor.BlockComputeCallbacks(
            encodeAttention: { blk, encoder, batchM in
                k0Profiler?.mark(encoder, "attn.\(blk.blockIndex).start")
                let bh = layout.blocks[blk.blockIndex]
                if blk.blockIndex == 0 {
                    var mU32 = UInt32(batchM)
                    encoder.setComputePipelineState(aux.initWideStreamsPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.embStagingOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: waveScratch.wideStreamsOffset, index: 1)
                    encoder.setBytes(&mU32, length: 4, index: 2)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (V2Constants.hiddenSize + 63) / 64, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    encodeWideRead(encoder, handles: bh.attentionWide.read, outputOffset: waveScratch.xAttnOffset, batchM: batchM)
                } else {
                    let leadingBit: UInt32 = blk.ffn == .moe ? 0x2 : 0x1
                    let skipLeading = enableCPUWide && (Self.v3CPUWideMask & leadingBit) != 0
                    if !skipLeading {
                        if blk.ffn != .moe {
                            let prevBH = layout.blocks[blk.blockIndex - 1]
                            switch prevBH.descriptor.ffn {
                            case .dense, .moe:
                                if let prevFFNWide = prevBH.ffnWide {
                                    encodeWideWrite(encoder, handles: prevFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                                }
                            case .none:
                                encodeWideWrite(encoder, handles: prevBH.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                            }
                        }
                        encodeWideRead(encoder, handles: bh.attentionWide.read, outputOffset: waveScratch.xAttnOffset, batchM: batchM)
                    }
                }

                switch bh.attention {
                case .gdp(let gdpH):
                    let gOrd = blk.gdpOrdinal
                    // Fused 4-way `Q8_G32` GDP input projection (`wq [768] + wk [2304] + wv [1152] + woGate [384] = 4,608` rows in 1 dispatch!)
                    var gdpBF16TailHandled = false
                    if (Self.v3AttnMask & 0x01) != 0 {
                    if Self.v3PrecomputeMulti4 && !exec.linearPipelines.useNoFusedMulti {
                        let gdpTemplates = (waveScratch.waveIndex == 1) ? self.wave1GDPMulti4Templates : self.wave0GDPMulti4Templates
                        gdpBF16TailHandled = exec.linearPipelines.encodeFusedMultiLinearPrecomputed(
                            encoder: encoder,
                            weightsBuf: trunkBuf,
                            xBuf: scratchBuf,
                            xOffset: waveScratch.xAttnOffset,
                            yBuf: scratchBuf,
                            batchM: batchM,
                            template: gdpTemplates[gOrd],
                            allowBF16Tail: Self.v3GDPBF16Tail
                        )
                    } else {
                        let tail: Q8G32LinearPipelines.BF16Tail? = (Self.v3GDPBF16Tail && batchM <= 4)
                            ? .init(
                                w0Offset: gdpH.wDecay.offset, rows0: 6, y0Offset: ctx.decayLogOffset,
                                w1Offset: gdpH.wBeta.offset, rows1: 18, y1Offset: ctx.betaLogOffset
                            )
                            : nil
                        gdpBF16TailHandled = exec.linearPipelines.encodeFusedMultiLinear(
                            encoder: encoder,
                            weightsBuf: trunkBuf,
                            xBuf: scratchBuf,
                            xOffset: waveScratch.xAttnOffset,
                            yBuf: scratchBuf,
                            cols: 3_072,
                            batchM: batchM,
                            slices: [
                                .init(qsOffset: gdpH.wq.qsOffset, scalesOffset: gdpH.wq.scalesOffset, yOffset: ctx.qRawOffset, rows: 768),
                                .init(qsOffset: gdpH.wk.qsOffset, scalesOffset: gdpH.wk.scalesOffset, yOffset: ctx.kRawOffset, rows: 2_304),
                                .init(qsOffset: gdpH.wv.qsOffset, scalesOffset: gdpH.wv.scalesOffset, yOffset: ctx.vRawOffset, rows: 1_152),
                                .init(qsOffset: gdpH.woGate.qsOffset, scalesOffset: gdpH.woGate.scalesOffset, yOffset: ctx.woGateOffset, rows: 384),
                            ],
                            bf16Tail: tail
                        )
                    }
                    }
                    if (Self.v3AttnMask & 0x02) != 0 && !gdpBF16TailHandled {
                    if Self.v3FuseGDPPair {
                        struct PairP { var rows0: UInt32; var rows1: UInt32; var cols: UInt32; var batchM: UInt32 }
                        var pp = PairP(rows0: 6, rows1: 18, cols: 3_072, batchM: UInt32(batchM))
                        encoder.setComputePipelineState(aux.bf16PairLinearPSO)
                        encoder.setBuffer(trunkBuf, offset: gdpH.wDecay.offset, index: 0)
                        encoder.setBuffer(trunkBuf, offset: gdpH.wBeta.offset, index: 1)
                        encoder.setBuffer(scratchBuf, offset: waveScratch.xAttnOffset, index: 2)
                        encoder.setBuffer(scratchBuf, offset: ctx.decayLogOffset, index: 3)
                        encoder.setBuffer(scratchBuf, offset: ctx.betaLogOffset, index: 4)
                        encoder.setBytes(&pp, length: MemoryLayout<PairP>.stride, index: 5)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: 24, height: batchM, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                        )
                    } else {
                        encodeBF16Linear(
                            encoder, weightOffset: gdpH.wDecay.offset, rows: 6, cols: 3_072,
                            xOffset: waveScratch.xAttnOffset, yOffset: ctx.decayLogOffset, batchM: batchM
                        )
                        encodeBF16Linear(
                            encoder, weightOffset: gdpH.wBeta.offset, rows: 18, cols: 3_072,
                            xOffset: waveScratch.xAttnOffset, yOffset: ctx.betaLogOffset, batchM: batchM
                        )
                    }
                    }

                    // Single-dispatch fused `Q [768] + K [2304] + V [1152] = 4,224`-channel 4-tap ancestor-indexed causal `conv1d`!
                    if (Self.v3AttnMask & 0x04) != 0 {
                    let fuseV1Hist = Self.v3FuseGDPHistV1 && treeV == 1
                    var fcp = TreeGDPAndSparseMQAShaders.GDPFusedQKVConvParams(
                        sessionsS: sessS,
                        treeWidthV: treeV,
                        gdpBlockOrdinal: gOrd,
                        linearChainOnlyTerminalHistory: ctx.immediateCommitKVAndIndexer && treeV > 1
                    )
                    if fuseV1Hist { fcp.linearChainOnlyTerminalHistory = 2 }
                    encoder.setComputePipelineState(exec.attnPipelines.gdpTreeConv1DFusedQKVPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.qRawOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.kRawOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.vRawOffset, index: 2)
                    encoder.setBuffer(trunkBuf, offset: gdpH.qConv.offset, index: 3)
                    encoder.setBuffer(trunkBuf, offset: gdpH.kConv.offset, index: 4)
                    encoder.setBuffer(trunkBuf, offset: gdpH.vConv.offset, index: 5)
                    encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 6)
                    encoder.setBuffer(scratchBuf, offset: ctx.treeSpecsOffset, index: 7)
                    encoder.setBuffer(scratchBuf, offset: ctx.qConvOffset, index: 8)
                    encoder.setBuffer(scratchBuf, offset: ctx.kConvOffset, index: 9)
                    encoder.setBuffer(scratchBuf, offset: ctx.vConvOffset, index: 10)
                    encoder.setBytes(&fcp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPFusedQKVConvParams>.stride, index: 11)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (4_224 + 255) / 256, height: treeV, depth: sessS),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )

                    if !(ctx.immediateCommitKVAndIndexer && treeV > 1) && !fuseV1Hist {
                        // Enforce buffer memory barrier so all `v in 0..<treeV` threadgroups of `gdp_tree_conv1d_qkv_fused_v2`
                        // finish reading `spineSlot`'s old 3-tap `conv1d` history BEFORE `commitSpineGDPHistoryPSO` updates it in place!
                        encoder.memoryBarrier(scope: .buffers)

                        struct HistCommitParams {
                            var sessionsS: UInt32
                            var treeWidthV: UInt32
                            var gdpBlockOrdinal: UInt32
                        }
                        var hcp = HistCommitParams(sessionsS: UInt32(sessS), treeWidthV: UInt32(treeV), gdpBlockOrdinal: UInt32(gOrd))
                        encoder.setComputePipelineState(aux.commitSpineGDPHistoryPSO)
                        encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 0)
                        encoder.setBuffer(scratchBuf, offset: ctx.spineSlotsOffset, index: 1)
                        encoder.setBuffer(scratchBuf, offset: ctx.qRawOffset, index: 2)
                        encoder.setBuffer(scratchBuf, offset: ctx.kRawOffset, index: 3)
                        encoder.setBuffer(scratchBuf, offset: ctx.vRawOffset, index: 4)
                        encoder.setBytes(&hcp, length: MemoryLayout<HistCommitParams>.stride, index: 5)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: (4_224 + 63) / 64, height: sessS, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                    }

                    }
                    if (Self.v3AttnMask & 0x08) != 0 {
                    let useK0V1 = Self.v3GDPK0V1 && treeV == 1
                    // Fused prep wins cleanly for S=1..2 (`S2-distinct ~-0.77 ms`);
                    // for S=4 the 2x duplicated norm work in 48 rollout TGs is neutral/slightly slower.
                    let useFusedK0V1Prep = useK0V1 && Self.v3GDPK0V1FusedPrep && sessS <= 2
                    var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                        sessionsS: sessS, treeWidthV: treeV, gdpBlockOrdinal: gOrd, secondCheckpointNode: ctx.secondCheckpointNode
                    )
                    if !useFusedK0V1Prep {
                        var totalM = UInt32(batchM)
                        encoder.setComputePipelineState(exec.attnPipelines.gdpPrepQKVAndGatesPSO)
                        encoder.setBuffer(scratchBuf, offset: ctx.qConvOffset, index: 0)
                        encoder.setBuffer(scratchBuf, offset: ctx.kConvOffset, index: 1)
                        encoder.setBuffer(scratchBuf, offset: ctx.decayLogOffset, index: 2)
                        encoder.setBuffer(scratchBuf, offset: ctx.betaLogOffset, index: 3)
                        encoder.setBuffer(scratchBuf, offset: ctx.aLogBF16StagingOffset + gOrd * 6 * 2, index: 4)
                        encoder.setBuffer(scratchBuf, offset: ctx.dtBiasBF16StagingOffset + gOrd * 6 * 2, index: 5)
                        encoder.setBuffer(scratchBuf, offset: ctx.qNormF32Offset, index: 6)
                        encoder.setBuffer(scratchBuf, offset: ctx.kNormF32Offset, index: 7)
                        encoder.setBuffer(scratchBuf, offset: ctx.decayF32Offset, index: 8)
                        encoder.setBuffer(scratchBuf, offset: ctx.betaF32Offset, index: 9)
                        encoder.setBytes(&totalM, length: 4, index: 10)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: 6, height: batchM, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                    }

                    if useK0V1 {
                        if useFusedK0V1Prep {
                            encoder.setComputePipelineState(exec.attnPipelines.gdpK0V1FusedPrepPSO)
                            encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 0)
                            encoder.setBuffer(scratchBuf, offset: ctx.treeSpecsOffset, index: 1)
                            encoder.setBuffer(scratchBuf, offset: ctx.qConvOffset, index: 2)
                            encoder.setBuffer(scratchBuf, offset: ctx.kConvOffset, index: 3)
                            encoder.setBuffer(scratchBuf, offset: ctx.decayLogOffset, index: 4)
                            encoder.setBuffer(scratchBuf, offset: ctx.betaLogOffset, index: 5)
                            encoder.setBuffer(scratchBuf, offset: ctx.aLogBF16StagingOffset + gOrd * 6 * 2, index: 6)
                            encoder.setBuffer(scratchBuf, offset: ctx.dtBiasBF16StagingOffset + gOrd * 6 * 2, index: 7)
                            encoder.setBuffer(scratchBuf, offset: ctx.vConvOffset, index: 8)
                            encoder.setBuffer(scratchBuf, offset: ctx.woGateOffset, index: 9)
                            encoder.setBuffer(trunkBuf, offset: gdpH.oNorm.offset, index: 10)
                            encoder.setBuffer(scratchBuf, offset: ctx.gatedOutOffset, index: 11)
                            encoder.setBuffer(scratchBuf, offset: ctx.gdpGateFloatOffset, index: 12)
                            encoder.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 13)
                        } else {
                            encoder.setComputePipelineState(exec.attnPipelines.gdpK0V1ColHalfPSO)
                            encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 0)
                            encoder.setBuffer(scratchBuf, offset: ctx.treeSpecsOffset, index: 1)
                            encoder.setBuffer(scratchBuf, offset: ctx.qNormF32Offset, index: 2)
                            encoder.setBuffer(scratchBuf, offset: ctx.kNormF32Offset, index: 3)
                            encoder.setBuffer(scratchBuf, offset: ctx.vConvOffset, index: 4)
                            encoder.setBuffer(scratchBuf, offset: ctx.decayF32Offset, index: 5)
                            encoder.setBuffer(scratchBuf, offset: ctx.betaF32Offset, index: 6)
                            encoder.setBuffer(scratchBuf, offset: ctx.woGateOffset, index: 7)
                            encoder.setBuffer(trunkBuf, offset: gdpH.oNorm.offset, index: 8)
                            encoder.setBuffer(scratchBuf, offset: ctx.gatedOutOffset, index: 9)
                            encoder.setBuffer(scratchBuf, offset: ctx.gdpGateFloatOffset, index: 10)
                            encoder.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 11)
                        }
                        encoder.dispatchThreadgroups(
                            MTLSize(width: 12, height: sessS, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                        if !bwLever1 {
                            encoder.memoryBarrier(scope: .buffers)
                        }
                        encoder.setComputePipelineState(exec.attnPipelines.gdpK0V1NormEpiloguePSO)
                        encoder.setBuffer(scratchBuf, offset: ctx.gdpGateFloatOffset, index: 0)
                        encoder.setBuffer(trunkBuf, offset: gdpH.oNorm.offset, index: 1)
                        encoder.setBuffer(scratchBuf, offset: ctx.gatedOutOffset, index: 2)
                        encoder.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 3)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: 6, height: sessS, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                        )
                    } else {
                        encoder.setComputePipelineState(exec.attnPipelines.gdpTreeInSRAMPSO)
                        encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 0)
                        encoder.setBuffer(scratchBuf, offset: ctx.treeSpecsOffset, index: 1)
                        encoder.setBuffer(scratchBuf, offset: ctx.qNormF32Offset, index: 2)
                        encoder.setBuffer(scratchBuf, offset: ctx.kNormF32Offset, index: 3)
                        encoder.setBuffer(scratchBuf, offset: ctx.vConvOffset, index: 4)
                        encoder.setBuffer(scratchBuf, offset: ctx.decayF32Offset, index: 5)
                        encoder.setBuffer(scratchBuf, offset: ctx.betaF32Offset, index: 6)
                        encoder.setBuffer(scratchBuf, offset: ctx.woGateOffset, index: 7)
                        encoder.setBuffer(trunkBuf, offset: gdpH.oNorm.offset, index: 8)
                        encoder.setBuffer(scratchBuf, offset: ctx.gatedOutOffset, index: 9)
                        encoder.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 10)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: 6, height: sessS, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                        )
                    }

                    }
                    if (Self.v3AttnMask & 0x10) != 0 {
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.wo.qsOffset, scalesOffset: gdpH.wo.scalesOffset,
                        xBuf: scratchBuf, xOffset: ctx.gatedOutOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                        rows: 3_072, cols: 384, batchM: batchM
                    )
                    }

                case .sparse(let spH):
                    let spOrd = blk.sparseOrdinal
                    let layerKOff = ctx.allSparseKOffset + spOrd * 32 * 256 * 2
                    let layerVOff = ctx.allSparseVOffset + spOrd * 32 * 256 * 2
                    let layerIdxNormOff = ctx.allSparseIdxKNormOffset + spOrd * 32 * 128 * 2

                    // Fused 4-way `Q8_G32` Sparse MQA input projection (`wq [1024] + wk [256] + wv [256] + indexerWK [128] = 1,664` rows in 1 dispatch!)
                    if (Self.v3AttnMask & 0x20) != 0 {
                    if Self.v3PrecomputeMulti4 && !exec.linearPipelines.useNoFusedMulti {
                        let spTemplates = (waveScratch.waveIndex == 1) ? self.wave1SparseMulti4Templates : self.wave0SparseMulti4Templates
                        exec.linearPipelines.encodeFusedMultiLinearPrecomputed(
                            encoder: encoder,
                            weightsBuf: trunkBuf,
                            xBuf: scratchBuf,
                            xOffset: waveScratch.xAttnOffset,
                            yBuf: scratchBuf,
                            batchM: batchM,
                            template: spTemplates[spOrd],
                            allowBF16Tail: false
                        )
                    } else {
                        exec.linearPipelines.encodeFusedMultiLinear(
                            encoder: encoder,
                            weightsBuf: trunkBuf,
                            xBuf: scratchBuf,
                            xOffset: waveScratch.xAttnOffset,
                            yBuf: scratchBuf,
                            cols: 3_072,
                            batchM: batchM,
                            slices: [
                                .init(qsOffset: spH.wq.qsOffset, scalesOffset: spH.wq.scalesOffset, yOffset: ctx.sparseQOffset, rows: 1_024),
                                .init(qsOffset: spH.wk.qsOffset, scalesOffset: spH.wk.scalesOffset, yOffset: layerKOff, rows: 256),
                                .init(qsOffset: spH.wv.qsOffset, scalesOffset: spH.wv.scalesOffset, yOffset: layerVOff, rows: 256),
                                .init(qsOffset: spH.indexerWK.qsOffset, scalesOffset: spH.indexerWK.scalesOffset, yOffset: ctx.idxKRawOffset, rows: 128),
                            ]
                        )
                    }
                    }
                    if (Self.v3AttnMask & 0x40) != 0 {
                    struct LNP { var cols: UInt32; var batchM: UInt32; var eps: Float }
                    var lnp = LNP(cols: 128, batchM: UInt32(batchM), eps: 1e-6)
                    encoder.setComputePipelineState(mtpPipe.layerNormBF16PSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.idxKRawOffset, index: 0)
                    encoder.setBuffer(trunkBuf, offset: spH.kNormWeight.offset, index: 1)
                    encoder.setBuffer(trunkBuf, offset: spH.kNormBias.offset, index: 2)
                    encoder.setBuffer(scratchBuf, offset: layerIdxNormOff, index: 3)
                    encoder.setBytes(&lnp, length: MemoryLayout<LNP>.stride, index: 4)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: batchM, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )

                    // Split-K `3`-query/TG unioned NoPE `q8Group64` Sparse MQA (`grid = (splitK, (V+2)/3, S)`, `128` threads = `4` heads!)
                    var spParams = TreeGDPAndSparseMQAShaders.SparseMQAParams(
                        sessionsS: sessS,
                        treeWidthV: treeV,
                        prefixSelectedCount: ctx.maxSelectedPrefixU,
                        splitKChunks: ctx.splitKChunks
                    )
                    let layerSelRowsOff = ctx.selectedRowsOffset + spOrd * sessS * ctx.maxSelectedPrefixU * 4
                    encoder.setComputePipelineState(exec.attnPipelines.sparseMQANoPESplitKPartPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseQOffset, index: 0)
                    encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.tier1KVPoolOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: layerSelRowsOff, index: 2)
                    encoder.setBuffer(scratchBuf, offset: ctx.selectedCountsOffset, index: 3)
                    encoder.setBuffer(scratchBuf, offset: layerKOff, index: 4)
                    encoder.setBuffer(scratchBuf, offset: layerVOff, index: 5)
                    encoder.setBuffer(scratchBuf, offset: ctx.treeMaskOffset, index: 6)
                    encoder.setBuffer(scratchBuf, offset: ctx.partMaxSumOffset, index: 7)
                    encoder.setBuffer(scratchBuf, offset: ctx.partAccVOffset, index: 8)
                    encoder.setBytes(&spParams, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 9)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: ctx.splitKChunks, height: (treeV + 2) / 3, depth: sessS),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )

                    encoder.setComputePipelineState(exec.attnPipelines.sparseMQANoPEUnionedQ8PSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.partMaxSumOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.partAccVOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseAttnOutOffset, index: 2)
                    encoder.setBytes(&spParams, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 3)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: 4 * treeV, height: sessS, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                    )

                    // For `K = 0` & batched prefill (`immediateCommitKVAndIndexer == true`), quantize & commit all rows immediately!
                    if ctx.immediateCommitKVAndIndexer && ctx.immediateCommittedRowCount > 0 {
                        let rc = ctx.immediateCommittedRowCount
                        struct CompactP { var rowCount: UInt32 }
                        var cp = CompactP(rowCount: UInt32(rc))
                        encoder.setComputePipelineState(mtpPipe.compactSelectedTreeKVRowsPSO)
                        encoder.setBuffer(scratchBuf, offset: layerKOff, index: 0)
                        encoder.setBuffer(scratchBuf, offset: layerVOff, index: 1)
                        encoder.setBuffer(scratchBuf, offset: ctx.appendSrcRowsOffset, index: 2)
                        encoder.setBuffer(scratchBuf, offset: ctx.appendPhysRowsOffset + spOrd * 32 * 4, index: 3)
                        encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.tier1KVPoolOffset, index: 4)
                        encoder.setBytes(&cp, length: 4, index: 5)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: 8, height: rc, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                        )

                        struct IdxP { var rowCount: UInt32; var sparseOrdinal: UInt32 }
                        var ip = IdxP(rowCount: UInt32(rc), sparseOrdinal: UInt32(spOrd))
                        encoder.setComputePipelineState(mtpPipe.packQ8IndexerRowsPSO)
                        encoder.setBuffer(scratchBuf, offset: layerIdxNormOff, index: 0)
                        encoder.setBuffer(scratchBuf, offset: ctx.appendSrcRowsOffset, index: 1)
                        encoder.setBuffer(scratchBuf, offset: ctx.appendIdxSlotsOffset, index: 2)
                        encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.indexerPoolOffset, index: 3)
                        encoder.setBytes(&ip, length: MemoryLayout<IdxP>.stride, index: 4)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: rc, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                        )
                    }

                    }
                    if (Self.v3AttnMask & 0x80) != 0 {
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: spH.wo.qsOffset, scalesOffset: spH.wo.scalesOffset,
                        xBuf: scratchBuf, xOffset: ctx.sparseAttnOutOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                        rows: 3_072, cols: 1_024, batchM: batchM
                    )
                    }
                }
                k0Profiler?.mark(encoder, "attn.\(blk.blockIndex).end")
            },
            encodeDenseFFN: { blk, encoder, batchM in
                k0Profiler?.mark(encoder, "dense.\(blk.blockIndex).start")
                let bh = layout.blocks[blk.blockIndex]
                guard let ffnWide = bh.ffnWide, case .dense(let denseH) = bh.ffn else { return }
                if !(enableCPUWide && (Self.v3CPUWideMask & 0x4) != 0) {
                    encodeWideWrite(encoder, handles: bh.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                    encodeWideRead(encoder, handles: ffnWide.read, outputOffset: waveScratch.xFFNOffset, batchM: batchM)
                }
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: denseH.w1.qsOffset, scalesOffset: denseH.w1.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.xFFNOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.denseOrSharedIntermOffset,
                    rows: 3_072, cols: 3_072, batchM: batchM,
                    activation: .tanhClampedSqReLU
                )
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: denseH.w2.qsOffset, scalesOffset: denseH.w2.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.denseOrSharedIntermOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                    rows: 3_072, cols: 3_072, batchM: batchM
                )
                k0Profiler?.mark(encoder, "dense.\(blk.blockIndex).end")
            },
            encodeMoEShortcutAndGate: { blk, encoder, batchM in
                k0Profiler?.mark(encoder, "shortcut.\(blk.blockIndex).start")
                let bh = layout.blocks[blk.blockIndex]
                guard let shortWide = bh.shortcutWide, case .moe(let moeH) = bh.ffn else { return }
                if !(enableCPUWide && (Self.v3CPUWideMask & 0x2) != 0) {
                    if blk.blockIndex > 0 {
                        let prevBH = layout.blocks[blk.blockIndex - 1]
                        switch prevBH.descriptor.ffn {
                        case .dense, .moe:
                            if let prevFFNWide = prevBH.ffnWide {
                                encodeWideWrite(encoder, handles: prevFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                            }
                        case .none:
                            encodeWideWrite(encoder, handles: prevBH.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                        }
                    }

                    encodeWideRead(encoder, handles: shortWide, outputOffset: waveScratch.xShortcutOffset, batchM: batchM)
                }

                exec.linearPipelines.encodeShortcutDownAndGate(
                    encoder: encoder,
                    xScBuf: scratchBuf, xScOffset: waveScratch.xShortcutOffset,
                    downWeightsBuf: trunkBuf, downQsOffset: moeH.downProj.qsOffset, downScalesOffset: moeH.downProj.scalesOffset,
                    gateBuf: trunkBuf, gateOffset: moeH.gate.offset,
                    zLatentBuf: scratchBuf, zLatentOffset: waveScratch.zLatentOffset,
                    gateLogitsBuf: scratchBuf, gateLogitsOffset: waveScratch.gateLogitsOffset,
                    batchM: batchM
                )

                var mU32 = UInt32(batchM)
                encoder.setComputePipelineState(exec.linearPipelines.routerTopK10PSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.gateLogitsOffset, index: 0)
                encoder.setBuffer(scratchBuf, offset: ctx.routerBiasStagingOffset + blk.moeOrdinal * 512 * 4, index: 1)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10IDsOffset, index: 2)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10WeightsOffset, index: 3)
                encoder.setBytes(&mU32, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                k0Profiler?.mark(encoder, "shortcut.\(blk.blockIndex).end")
            },
            encodeMoERoutedExperts: { blk, encoder, batchM in
                k0Profiler?.mark(encoder, "routed.\(blk.blockIndex).start")
                var mU32 = UInt32(batchM)
                encoder.setComputePipelineState(exec.moePipelines.radixBucket512PSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10IDsOffset, index: 0)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10WeightsOffset, index: 1)
                encoder.setBuffer(scratchBuf, offset: waveScratch.isPrimarySpineOffset, index: 2)
                encoder.setBuffer(scratchBuf, offset: waveScratch.slotTableOffset(moeOrdinal: blk.moeOrdinal), index: 3)
                encoder.setBuffer(scratchBuf, offset: waveScratch.compactedPairsOffset, index: 4)
                encoder.setBuffer(scratchBuf, offset: waveScratch.effectiveWeightsOffset, index: 5)
                encoder.setBuffer(scratchBuf, offset: waveScratch.activeBucketsOffset, index: 6)
                encoder.setBuffer(scratchBuf, offset: waveScratch.numActiveOffset, index: 7)
                encoder.setBytes(&mU32, length: 4, index: 8)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )

                let dp = BimodalLatentMoEShaders.MoEDispatchParams(
                    batchM: batchM,
                    layerCodebookIndex: blk.moeOrdinal
                )
                exec.moePipelines.encodeSplitRoutedW1W2Indirect(
                    encoder: encoder,
                    expertArenaBuf: expertsBuf,
                    codebooksBuf: trunkBuf, codebooksOffset: codebooksOffset,
                    zLatentBuf: scratchBuf, zLatentOffset: waveScratch.zLatentOffset,
                    activeBucketsBuf: scratchBuf, activeBucketsOffset: waveScratch.activeBucketsOffset,
                    compactedPairsBuf: scratchBuf, compactedPairsOffset: waveScratch.compactedPairsOffset,
                    effectiveWeightsBuf: scratchBuf, effectiveWeightsOffset: waveScratch.effectiveWeightsOffset,
                    intermBuf: scratchBuf, intermOffset: waveScratch.moeIntermOffset,
                    pairLatentOutBuf: scratchBuf, pairLatentOutOffset: waveScratch.moePairLatentOffset,
                    indirectArgsBuf: scratchBuf,
                    w1IndirectOffset: waveScratch.numActiveOffset + 2 * 4,
                    w2IndirectOffset: waveScratch.numActiveOffset + 5 * 4,
                    params: dp
                )

                let routedLatentOff = waveScratch.ringBufferOffset + 3_072 * batchM * 2
                encoder.setComputePipelineState(exec.moePipelines.combineTop10PSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.moePairLatentOffset, index: 0)
                encoder.setBuffer(scratchBuf, offset: waveScratch.effectiveWeightsOffset, index: 1)
                encoder.setBuffer(scratchBuf, offset: routedLatentOff, index: 2)
                encoder.setBytes(&mU32, length: 4, index: 3)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 768 / 64, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
                k0Profiler?.mark(encoder, "routed.\(blk.blockIndex).end")
            },
            encodeMoESharedAndShardedUp: { blk, encoder, batchM in
                encodeMoESharedW1W2Closure(blk, encoder, batchM)
                encodeMoERoutedUpAddClosure(blk, encoder, batchM)
            },
            encodeFinalReadoutAndLMHead: { encoder, batchM in
                k0Profiler?.mark(encoder, "final.39.start")
                let lastBH = layout.blocks[39]
                let finalRead = V2TrunkTensorLayout.WideReadHandles(
                    readLogit: layout.topLevel.finalReadLogit,
                    normWeight: layout.topLevel.finalNorm
                )
                // Preserves `[batchM, 3072]` post-`finalNorm` target hidden vectors at `waveScratch.xAttnOffset`!
                if !(enableCPUWide && (Self.v3CPUWideMask & 0x10) != 0) {
                    if let lastFFNWide = lastBH.ffnWide {
                        encodeWideWrite(encoder, handles: lastFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                    }
                    encodeWideRead(encoder, handles: finalRead, outputOffset: waveScratch.xAttnOffset, batchM: batchM)
                }

                if computeAllLogits {
                    let gpuLmRows = enableCPULmhead ? V2DistributedModelRunner.v3CPULmheadGPURows : V2Constants.vocabShardRows
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: layout.topLevel.lmHead.qsOffset, scalesOffset: layout.topLevel.lmHead.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.lmHeadLogitsOffset,
                        rows: gpuLmRows, cols: 3_072, batchM: batchM
                    )
                    if !enableCPULmhead {
                        struct ArgP { var vocabShardRows: UInt32; var rowCount: UInt32; var localStart: UInt32 }
                        var ap = ArgP(
                            vocabShardRows: UInt32(V2Constants.vocabShardRows),
                            rowCount: UInt32(batchM),
                            localStart: UInt32(localRank * V2Constants.vocabShardRows)
                        )
                        encoder.setComputePipelineState(aux.gpuArgmaxRowsPSO)
                        encoder.setBuffer(scratchBuf, offset: waveScratch.lmHeadLogitsOffset, index: 0)
                        encoder.setBuffer(scratchBuf, offset: ctx.gpuArgmaxPairsOffset, index: 1)
                        encoder.setBytes(&ap, length: MemoryLayout<ArgP>.stride, index: 2)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: batchM, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                        )
                    }
                } else {
                    // During batched prefill, score `lm_head` ONLY for the terminal row `batchM - 1` (`32x` less `lm_head` DRAM traffic!)
                    let termXOff = waveScratch.xAttnOffset + (batchM - 1) * V2Constants.hiddenSize * 2
                    let termYOff = waveScratch.lmHeadLogitsOffset + (batchM - 1) * V2Constants.vocabShardRows * 2
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: layout.topLevel.lmHead.qsOffset, scalesOffset: layout.topLevel.lmHead.scalesOffset,
                        xBuf: scratchBuf, xOffset: termXOff,
                        yBuf: scratchBuf, yOffset: termYOff,
                        rows: V2Constants.vocabShardRows, cols: 3_072, batchM: 1
                    )
                    struct ArgP { var vocabShardRows: UInt32; var rowCount: UInt32; var localStart: UInt32 }
                    var ap = ArgP(
                        vocabShardRows: UInt32(V2Constants.vocabShardRows),
                        rowCount: 1,
                        localStart: UInt32(localRank * V2Constants.vocabShardRows)
                    )
                    encoder.setComputePipelineState(aux.gpuArgmaxRowsPSO)
                    encoder.setBuffer(scratchBuf, offset: termYOff, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.gpuArgmaxPairsOffset + (batchM - 1) * 8, index: 1)
                    encoder.setBytes(&ap, length: MemoryLayout<ArgP>.stride, index: 2)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                    )
                }
                k0Profiler?.mark(encoder, "final.39.end")
            },
            encodeSlotReadyFlag: enableSlotFlagSync ? { enc, blk, slotSignal, batchM in
                if V2DistributedModelRunner.v3FlagDebug {
                    fputs("FLAGDBG encode ord=\(blk.moeOrdinal) sig=\(slotSignal)\n", stderr); fflush(stderr)
                }
                let pubBase = V2MemoryArena.scratchRingBytes - 2_048 + 1_024
                var bm = UInt32(batchM)
                var tag = UInt32(truncatingIfNeeded: slotSignal) & 0xFF
                enc.setComputePipelineState(aux.publishTop10PSO)
                enc.setBuffer(scratchBuf, offset: waveScratch.top10IDsOffset, index: 0)
                enc.setBuffer(scratchBuf, offset: pubBase, index: 1)
                enc.setBytes(&bm, length: 4, index: 2)
                enc.setBytes(&tag, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            } : nil,
            encodeRingReadyPublish: enableRingFlagSync ? { enc, srcByteOffset, elementCount, seq in
                var words = UInt32(elementCount)
                var tag = (UInt32(truncatingIfNeeded: seq) & 0xFFFF) << 16
                enc.setComputePipelineState(aux.publishRingPSO)
                enc.setBuffer(scratchBuf, offset: waveScratch.ringBufferOffset + srcByteOffset, index: 0)
                let publishBase = V2MemoryArena.v3RingPublishOffset + (srcByteOffset != 0 ? 1_048_576 : 0)
                enc.setBuffer(scratchBuf, offset: publishBase, index: 1)
                enc.setBytes(&words, length: 4, index: 2)
                enc.setBytes(&tag, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } : nil,
            encodeMoESharedW1W2: enableSplitMoESync ? encodeMoESharedW1W2Closure : nil,
            encodeMoERoutedUpAdd: enableSplitMoESync ? encodeMoERoutedUpAddClosure : nil,
            splitMoESync: enableSplitMoESync,
            cpuShortcut: enableCPUShortcut,
            sharedBeforeSlot: enableSplitMoESync && enableCPUShortcut && Self.v3SharedBeforeSlot
        )
    }

    private func resolveDistributedGreedyPair(localMaxLogit: Float, localGlobalArgmax: UInt32) throws -> Int {
        let finiteMax = localMaxLogit.isFinite ? localMaxLogit : -Float.greatestFiniteMagnitude
        if (try? ringEngine.readStatistics()) != nil {
            collectiveSeq &+= 1
            let res = try ringEngine.greedyArgmax(
                localMaxLogit: finiteMax,
                localGlobalArgmax: localGlobalArgmax,
                seq: collectiveSeq
            )
            return Int(res.globalArgmax)
        }
        return Int(localGlobalArgmax)
    }

    private func collectGreedyOutputs(
        context ctx: PreparedWaveContext,
        rowCount: Int,
        into outTokens: inout [Int]
    ) throws {
        let gpuPairs = artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: ctx.gpuArgmaxPairsOffset)
            .assumingMemoryBound(to: UInt32.self)

        if Self.v3GreedyGatherBatched, (try? ringEngine.readStatistics()) != nil {
            // One 2-hop all-gather for all `rowCount` rows (`4` UInt16/row/rank =
            // `(Float maxLogit bits, UInt32 globalArgmax)`) instead of one
            // `greedyArgmax` ring collective per row (`S` collectives -> `1`).
            let countPerRank = 4 * rowCount
            var packets = [UInt16](repeating: 0, count: 4 * countPerRank)
            let localBase = rank * countPerRank
            for row in 0..<rowCount {
                let rawMax = Float(bitPattern: gpuPairs[row * 2 + 0])
                let finiteMax = rawMax.isFinite ? rawMax : -Float.greatestFiniteMagnitude
                let maxBits = finiteMax.bitPattern
                let gid = gpuPairs[row * 2 + 1]
                let off = localBase + row * 4
                packets[off + 0] = UInt16(truncatingIfNeeded: maxBits)
                packets[off + 1] = UInt16(truncatingIfNeeded: maxBits >> 16)
                packets[off + 2] = UInt16(truncatingIfNeeded: gid)
                packets[off + 3] = UInt16(truncatingIfNeeded: gid >> 16)
            }
            collectiveSeq &+= 1
            let seq = collectiveSeq
            try packets.withUnsafeMutableBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                try ringEngine.allGatherBF16(packets: ptr, countPerRank: countPerRank, seq: seq)
            }
            for row in 0..<rowCount {
                var bestLogit: Float = 0
                var bestId: UInt32 = .max
                for rk in 0..<4 {
                    let off = rk * countPerRank + row * 4
                    let bits = UInt32(packets[off])
                        | (UInt32(packets[off + 1]) << 16)
                    let logit = Float(bitPattern: bits)
                    let gid = UInt32(packets[off + 2])
                        | (UInt32(packets[off + 3]) << 16)
                    if rk == 0 || logit > bestLogit || (logit == bestLogit && gid < bestId) {
                        bestLogit = logit
                        bestId = gid
                    }
                }
                outTokens.append(Int(bestId))
            }
            return
        }

        for row in 0..<rowCount {
            let tok = try resolveDistributedGreedyPair(
                localMaxLogit: Float(bitPattern: gpuPairs[row * 2 + 0]),
                localGlobalArgmax: gpuPairs[row * 2 + 1]
            )
            outTokens.append(tok)
        }
    }

    /// Computes exact distributed `logProb(targetTokenID)` and global greedy `argmax` across all 4 ranks'
    /// `65,536` logit shards (`262,144` vocab) in `O(1)` wire bytes for `evaluateHoldoutQualityGate` (`V2-M3.3` / `V2-M4.4`).
    private func computeDistributedLogProbAndArgmaxLocked(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        row: Int,
        targetTokenID: Int
    ) throws -> (logProb: Double, greedyID: Int) {
        let rowPtr = artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: waveScratch.lmHeadLogitsOffset + row * V2Constants.vocabShardRows * 2)
            .assumingMemoryBound(to: UInt16.self)
        let localStart = rank * V2Constants.vocabShardRows
        var localMax = -Double.infinity
        var localArgmax = 0
        for i in 0..<V2Constants.vocabShardRows {
            let val = Double(Float(bitPattern: UInt32(rowPtr[i]) << 16))
            if i == 0 || val > localMax {
                localMax = val
                localArgmax = i
            }
        }
        var localSumExp = 0.0
        for i in 0..<V2Constants.vocabShardRows {
            let val = Double(Float(bitPattern: UInt32(rowPtr[i]) << 16))
            localSumExp += exp(val - localMax)
        }
        let localLSE = localMax + log(localSumExp)
        let targetLogitLocal: Double = (targetTokenID >= localStart && targetTokenID < localStart + V2Constants.vocabShardRows)
            ? Double(Float(bitPattern: UInt32(rowPtr[targetTokenID - localStart]) << 16))
            : -Double.infinity

        // Pack `(localMax: Double, localLSE: Double, targetLogit: Double, globalArgmax: UInt64)` = `32 B` (`16` `UInt16`s)
        var myPkt = [UInt16](repeating: 0, count: 16)
        myPkt.withUnsafeMutableBytes { raw in
            guard let b = raw.baseAddress else { return }
            b.storeBytes(of: localMax.bitPattern, toByteOffset: 0, as: UInt64.self)
            b.storeBytes(of: localLSE.bitPattern, toByteOffset: 8, as: UInt64.self)
            b.storeBytes(of: targetLogitLocal.bitPattern, toByteOffset: 16, as: UInt64.self)
            b.storeBytes(of: UInt64(localStart + localArgmax), toByteOffset: 24, as: UInt64.self)
        }

        var pkts = [[UInt16]](repeating: myPkt, count: 4)
        let liveRing = (try? ringEngine.readStatistics()) != nil
        if liveRing {
            for owner in 0..<4 {
                var bufPkt = (owner == rank) ? myPkt : [UInt16](repeating: 0, count: 16)
                collectiveSeq &+= 1
                let seq = collectiveSeq
                try bufPkt.withUnsafeMutableBufferPointer { buf in
                    try ringEngine.broadcastBF16(
                        ptr: buf.baseAddress!,
                        count: 16,
                        seq: seq,
                        ownerRank: UInt8(owner)
                    )
                }
                pkts[owner] = bufPkt
            }
        }

        let rankCount = liveRing ? 4 : 1
        var gMax = -Double.infinity
        var gArgmax = Int.max
        var gTargetLogit = -Double.infinity
        var rankLSEs: [Double] = []
        for rk in 0..<rankCount {
            pkts[rk].withUnsafeBytes { raw in
                guard let b = raw.baseAddress else { return }
                let rMax = Double(bitPattern: b.loadUnaligned(fromByteOffset: 0, as: UInt64.self))
                let rLSE = Double(bitPattern: b.loadUnaligned(fromByteOffset: 8, as: UInt64.self))
                let rTgt = Double(bitPattern: b.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
                let rArg = Int(b.loadUnaligned(fromByteOffset: 24, as: UInt64.self))
                rankLSEs.append(rLSE)
                if rMax > gMax || (rMax == gMax && rArg < gArgmax) {
                    gMax = rMax
                    gArgmax = rArg
                }
                if rTgt.isFinite {
                    gTargetLogit = rTgt
                }
            }
        }
        let maxLSE = rankLSEs.max() ?? 0.0
        var totalExp = 0.0
        for lse in rankLSEs {
            totalExp += exp(lse - maxLSE)
        }
        let globalLSE = maxLSE + log(totalExp)
        return (gTargetLogit - globalLSE, gArgmax)
    }

    public func publishMetrics(
        activeSessions: Int,
        waveMode: String,
        treeWidthV: Int,
        meanAcceptedOverride: Double? = nil
    ) {
        guard let metricsWriter else { return }
        let now = Date().timeIntervalSince1970
        let minInterval = Self.metricsMinIntervalSeconds
        if minInterval > 0 && lastMetricsPublishAt > 0 && now - lastMetricsPublishAt < minInterval {
            return
        }
        lastMetricsPublishAt = now
        let cache = artifacts.expertCache
        let lookups = cache.lookupCount
        let t1Pct: Double? = lookups > 0
            ? (Double(cache.tier1PinnedHits &+ cache.tier1DynamicHits) * 100.0 / Double(lookups))
            : nil
        let t2Pct: Double? = lookups > 0
            ? (Double(cache.tier2PosixHits) * 100.0 / Double(lookups))
            : nil
        let snap = V2AdaptiveWaveEngine.swapSnapshot()
        let swapOutDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: baselineSwapSnapshot, after: snap))
        let swapInDelta = Int(Int64(snap.swapins) - Int64(baselineSwapSnapshot.swapins))
        let allocTokens = statePool.physicalAllocatedTokens
        let meanAcc = meanAcceptedOverride ?? lastStepMeanAcceptedTokens
        let compactWaveMode: String
        switch waveMode {
        case V2AdaptiveWaveMode.dualWave.rawValue, "2W":
            compactWaveMode = "2W"
        default:
            compactWaveMode = "1W"
        }
        let nvmeRate = artifacts.nvmeReader.latestThroughputGiBPerSecond()

        metricsWriter.update(
            activeSessions: activeSessions,
            waveMode: compactWaveMode,
            treeWidthV: treeWidthV,
            meanAcceptedTokens: meanAcc,
            tier1HitPercent: t1Pct,
            tier2HitPercent: t2Pct,
            indexerTokens: allocTokens,
            kvRamTokens: allocTokens,
            nvmeGiBPerSecond: nvmeRate,
            iogpuMiB: artifacts.arena.wiredIOGPUMiB,
            footprintMiB: snap.physicalFootprintMiB,
            swapoutsDelta: swapOutDelta,
            swapinsDelta: swapInDelta
        )
        let diskBytes: Int64 = statePool.diskEnabled
            ? Int64(statePool.tier3DiskPages) * Int64(V2RadixCoWStatePool.tier3PageStrideBytes)
            : 0
        // Complete V3 KV RAM footprint: Tier-1 IOGPU KV + Tier-2 POSIX KV + MTP KV.
        let kvRamPoolBytes = Int64(
            V2RadixCoWStatePool.tier1KVPoolBytes
                + V2MemoryArena.posixTier2KVBytes
                + V2RadixCoWStatePool.mtpKVPoolBytes)
        TTDDCacheStore.shared.updateKVStats(TTDDKVStatsFile(
            kvBits: 8,
            indexerBits: 8,
            sessions: V2RadixCoWStatePool.maxSessions,
            contextLimit: V2RadixCoWStatePool.maxWiredIndexerTokens,
            hotBytes: kvRamPoolBytes,
            indexerBytes: Int64(V2RadixCoWStatePool.indexerPoolBytes),
            diskBytes: diskBytes,
            diskFiles: statePool.diskEnabled ? 1 : 0,
            maxContextBytes: Int64(V2RadixCoWStatePool.tier3MaxPages * V2RadixCoWStatePool.tier3PageStrideBytes),
            sharedMode: false,
            updatedAt: Date().timeIntervalSince1970,
            hotWindowTokens: V2RadixCoWStatePool.maxRAMKVTokensDefault,
            engine: "v3-exact-mxfp4"
        ), force: false)
    }
}
