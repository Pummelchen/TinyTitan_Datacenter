import Foundation
import Metal

let mslSource = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float v2_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }
inline float4 v2_bf16x4_to_f32(ulong packed) {
    return float4(
        as_type<float>(uint(packed & 0xFFFFul) << 16),
        as_type<float>(uint((packed >> 16) & 0xFFFFul) << 16),
        as_type<float>(uint((packed >> 32) & 0xFFFFul) << 16),
        as_type<float>(uint((packed >> 48) & 0xFFFFul) << 16)
    );
}
inline ushort v2_f32_to_bf16_rne(float val) {
    uint bits = as_type<uint>(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return ushort((bits >> 16) | 0x0040u);
    uint lsb = (bits >> 16) & 1u;
    return ushort((bits + 0x7FFFu + lsb) >> 16);
}
inline float v2_e8m0_scale(uchar e) { return as_type<float>(uint(e) << 23); }
inline float v2_nemo_sqrelu(float x) {
    float clamped = 16.0f * precise::tanh(x * 0.0625f);
    float r = fmax(0.0f, clamped);
    return r * r;
}
inline float v2_e2m1_nib(uint nib) {
    const uint mag = nib & 7u, e = mag >> 1u;
    const float base = (e == 0u) ? (0.5f * float(mag)) : (float(1u << (e - 1u)) * (1.0f + 0.5f * float(mag & 1u)));
    return ((nib & 8u) != 0u) ? -base : base;
}

struct V2Q8LinearParams { uint rows; uint cols; uint batchM; uint activationMode; };
struct ActiveBucket { ushort expertID; ushort format; uint startOffset; uint count; uint pad; ulong arenaByteOffset; };
struct MoEParams { uint batchM; uint layerCB; };

// ============================================================================
// PART A: Q8_G32 TRUNK M=20 CANDIDATES (`316,672` exact per-rank rows = `1,033.6 MiB`)
// ============================================================================

// Candidate T1: `BM=24, BN=64, BK=32` register-prefetched (`5` TGs/core = `20` warps/core)
kernel void q8_mma_bm24_bn64_pref(
    device const char*          qs       [[buffer(0)]],
    device const half*          dScales  [[buffer(1)]],
    device const ushort*        xBF16    [[buffer(2)]],
    device ushort*              yBF16    [[buffer(3)]],
    constant V2Q8LinearParams&  p        [[buffer(4)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_a[24][34]; // 1,632 B
    threadgroup half tg_b[64][34]; // 4,352 B -> 5,984 B <= 6,553 B -> 5 TGs/core!
    const uint rowBase = tgid.x * 64u;
    if (rowBase >= p.rows) return;
    const uint M = min(24u, p.batchM), cols = p.cols, groups = cols >> 5u, sgN0 = simdId * 16u;

    simdgroup_matrix<half, 8, 8> acc00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> acc01 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> acc10 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> acc11 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> acc20 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> acc21 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);

    const uint bRow = tid >> 1u, bCol = (tid & 1u) << 4u, gRow = rowBase + bRow;
    const bool valid = gRow < p.rows;
    device const char* qPtr = valid ? (qs + ulong(gRow) * ulong(cols) + bCol) : qs;
    device const half* sPtr = valid ? (dScales + ulong(gRow) * ulong(groups)) : dScales;

    uint4 prefW = valid ? *(device const uint4*)(qPtr) : uint4(0u);
    half  prefS = valid ? sPtr[0] : 0.0h;

    for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
        *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
        *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
        *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
        *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;
        if (tid < 96u) {
            const uint aR = tid >> 2u, aC = (tid & 3u) << 3u;
            if (aR < M) {
                const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aR) * ulong(cols) + kOuter + aC);
                *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nk = kOuter + 32u;
        if (nk < cols && valid) {
            prefW = *(device const uint4*)(qPtr + nk);
            prefS = sPtr[nk >> 5u];
        }
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> b0, b1, a0, a1, a2;
            simdgroup_load(b0, &tg_b[sgN0 + 0u][kk], 34u, ulong2(0,0), true);
            simdgroup_load(b1, &tg_b[sgN0 + 8u][kk], 34u, ulong2(0,0), true);
            simdgroup_load(a0, &tg_a[0u][kk], 34u);
            simdgroup_load(a1, &tg_a[8u][kk], 34u);
            simdgroup_load(a2, &tg_a[16u][kk], 34u);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
            simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half* sgOut = &tg_b[simdId * 16u][0u];
    simdgroup_matrix<half, 8, 8> t0[3] = {acc00, acc10, acc20}, t1[3] = {acc01, acc11, acc21};
    for (uint ti = 0u; ti < 3u; ++ti) {
        const uint tm0 = ti * 8u;
        if (tm0 >= M) break;
        for (uint ns = 0u; ns < 2u; ++ns) {
            simdgroup_store(ns == 0u ? t0[ti] : t1[ti], sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = tm0 + (e >> 3u), gR = rowBase + sgN0 + ns * 8u + (e & 7u);
                if (dm < M && gR < p.rows) yBF16[ulong(dm) * ulong(p.rows) + gR] = v2_f32_to_bf16_rne(float(sgOut[e]));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Candidate T2: `BN=16, BK=128` 100%-CACHE-LINE-COALESCED (`16` rows x `128` cols = `128 B` sequential per row across `8` threads/row!)
//   - `128` threads = `16` rows x `8` threads/row: `8` adjacent threads read `128` CONTIGUOUS INT8 BYTES (`1` exact 128 B LPDDR5 cache line!!)
//   - `tg_b[16][130]` (`4,160 B`) + `tg_a[24][130]` (`6,240 B`) = `10,400 B <= 10,922 B` -> `3` TGs/core = `12` warps/core!
//   - ONLY `24` barriers for `3,072` cols (`4x` fewer barriers than `BK=32`!), and ONLY `2` float accumulators/warp (`2` warps split `N=16` into `8+8`, `2` warps split `M=24` into `12+12` -> `acc0, acc1` = ZERO register pressure!)
kernel void q8_mma_bn16_bk128_coal(
    device const char*          qs       [[buffer(0)]],
    device const half*          dScales  [[buffer(1)]],
    device const ushort*        xBF16    [[buffer(2)]],
    device ushort*              yBF16    [[buffer(3)]],
    constant V2Q8LinearParams&  p        [[buffer(4)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_b[16][130]; // 4,160 B
    threadgroup half tg_a[24][130]; // 6,240 B -> 10,400 B <= 10,922 B -> 3 TGs/core!
    const uint rowBase = tgid.x * 16u;
    if (rowBase >= p.rows) return;
    const uint M = min(24u, p.batchM), cols = p.cols, groups = cols >> 5u;

    // 4 warps partition (M=24 x N=16):
    //   simdId 0: M= 0..15, N=0..7  (2 accumulators!)
    //   simdId 1: M= 0..15, N=8..15 (2 accumulators!)
    //   simdId 2: M=16..23, N=0..7  (1 accumulator!)
    //   simdId 3: M=16..23, N=8..15 (1 accumulator!)
    const uint sgN0 = (simdId & 1u) * 8u;
    const uint sgM0 = (simdId >> 1u) * 16u;
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint bRow = tid >> 3u;        // 0..15
    const uint bSub = (tid & 7u) << 4u; // 0, 16, ..., 112 (128 contiguous bytes across 8 adjacent threads!)
    const uint gRow = rowBase + bRow;
    const bool valid = gRow < p.rows;
    device const char* qRow = valid ? (qs + ulong(gRow) * ulong(cols)) : qs;
    device const half* sRow = valid ? (dScales + ulong(gRow) * ulong(groups)) : dScales;

    uint4 prefW = valid ? *(device const uint4*)(qRow + bSub) : uint4(0u);
    half  prefS = valid ? sRow[bSub >> 5u] : 0.0h;

    for (uint kOuter = 0u; kOuter < cols; kOuter += 128u) {
        *(threadgroup half4*)(&tg_b[bRow][bSub + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
        *(threadgroup half4*)(&tg_b[bRow][bSub + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
        *(threadgroup half4*)(&tg_b[bRow][bSub + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
        *(threadgroup half4*)(&tg_b[bRow][bSub + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

        // 128 threads load 24 x 128 = 3,072 BF16s -> 24 BF16s = 3 x 8 BF16s per thread!
        for (uint idx = tid; idx < 384u; idx += 128u) {
            const uint aR = idx >> 4u;        // 0..23
            const uint aC = (idx & 15u) << 3u;// 0..120
            if (aR < M) {
                const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aR) * ulong(cols) + kOuter + aC);
                *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = kOuter + 128u;
        if (nk < cols && valid) {
            prefW = *(device const uint4*)(qRow + nk + bSub);
            prefS = sRow[(nk + bSub) >> 5u];
        }

        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> bTile, aTile;
            simdgroup_load(bTile, &tg_b[sgN0][kk], 130u, ulong2(0,0), true);
            if (sgM0 < M) {
                simdgroup_load(aTile, &tg_a[sgM0][kk], 130u);
                simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
            }
            if (sgM0 == 0u && M > 8u) {
                simdgroup_load(aTile, &tg_a[8u][kk], 130u);
                simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
    if (sgM0 < M && rowBase + sgN0 < p.rows) {
        simdgroup_store(acc0, sgOut, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = laneId; e < 64u; e += 32u) {
            const uint dm = sgM0 + (e >> 3u), gR = rowBase + sgN0 + (e & 7u);
            if (dm < M && gR < p.rows) yBF16[ulong(dm) * ulong(p.rows) + gR] = v2_f32_to_bf16_rne(sgOut[e]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sgM0 == 0u && M > 8u && rowBase + sgN0 < p.rows) {
        simdgroup_store(acc1, sgOut, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = laneId; e < 64u; e += 32u) {
            const uint dm = 8u + (e >> 3u), gR = rowBase + sgN0 + (e & 7u);
            if (dm < M && gR < p.rows) yBF16[ulong(dm) * ulong(p.rows) + gR] = v2_f32_to_bf16_rne(sgOut[e]);
        }
    }
}

// Candidate T3: `1`-BARRIER PING-PONG `BM=20, BN=64, BK=32` (`tg_ab[2][84][32] = 10,752 B <= 10,922 B` -> `3` TGs/core = `12` warps/core, ONLY `1` BARRIER PER `32` COLS!)
kernel void q8_mma_bm20_bn64_1bar(
    device const char*          qs       [[buffer(0)]],
    device const half*          dScales  [[buffer(1)]],
    device const ushort*        xBF16    [[buffer(2)]],
    device ushort*              yBF16    [[buffer(3)]],
    constant V2Q8LinearParams&  p        [[buffer(4)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_ab[2][84][32]; // 2 * 84 * 32 * 2 = 10,752 B <= 10,922 B -> 3 TGs/core!
    const uint rowBase = tgid.x * 64u;
    if (rowBase >= p.rows) return;
    const uint M = min(20u, p.batchM), cols = p.cols, groups = cols >> 5u, sgN0 = simdId * 16u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint bRow = tid >> 1u, bCol = (tid & 1u) << 4u, gRow = rowBase + bRow;
    const bool valid = gRow < p.rows;
    device const char* qPtr = valid ? (qs + ulong(gRow) * ulong(cols) + bCol) : qs;
    device const half* sPtr = valid ? (dScales + ulong(gRow) * ulong(groups)) : dScales;

    // Load stage 0
    {
        const uint4 w = valid ? *(device const uint4*)(qPtr) : uint4(0u);
        const half  s = valid ? sPtr[0] : 0.0h;
        *(threadgroup half4*)(&tg_ab[0][bRow][bCol + 0u])  = half4(as_type<char4>(w.x)) * s;
        *(threadgroup half4*)(&tg_ab[0][bRow][bCol + 4u])  = half4(as_type<char4>(w.y)) * s;
        *(threadgroup half4*)(&tg_ab[0][bRow][bCol + 8u])  = half4(as_type<char4>(w.z)) * s;
        *(threadgroup half4*)(&tg_ab[0][bRow][bCol + 12u]) = half4(as_type<char4>(w.w)) * s;
        if (tid < 80u) {
            const uint aR = tid >> 2u, aC = (tid & 3u) << 3u;
            if (aR < M) {
                const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aR) * ulong(cols) + aC);
                *(threadgroup half4*)(&tg_ab[0][64u + aR][aC + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_ab[0][64u + aR][aC + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_ab[0][64u + aR][aC + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_ab[0][64u + aR][aC + 4u]) = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint numSteps = cols >> 5u;
    for (uint step = 0u; step < numSteps; ++step) {
        const uint cur = step & 1u;
        const uint nxt = cur ^ 1u;
        const uint nk  = (step + 1u) << 5u;
        if (nk < cols) {
            const uint4 w = valid ? *(device const uint4*)(qPtr + nk) : uint4(0u);
            const half  s = valid ? sPtr[step + 1u] : 0.0h;
            *(threadgroup half4*)(&tg_ab[nxt][bRow][bCol + 0u])  = half4(as_type<char4>(w.x)) * s;
            *(threadgroup half4*)(&tg_ab[nxt][bRow][bCol + 4u])  = half4(as_type<char4>(w.y)) * s;
            *(threadgroup half4*)(&tg_ab[nxt][bRow][bCol + 8u])  = half4(as_type<char4>(w.z)) * s;
            *(threadgroup half4*)(&tg_ab[nxt][bRow][bCol + 12u]) = half4(as_type<char4>(w.w)) * s;
            if (tid < 80u) {
                const uint aR = tid >> 2u, aC = (tid & 3u) << 3u;
                if (aR < M) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aR) * ulong(cols) + nk + aC);
                    *(threadgroup half4*)(&tg_ab[nxt][64u + aR][aC + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_ab[nxt][64u + aR][aC + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_ab[nxt][64u + aR][aC + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_ab[nxt][64u + aR][aC + 4u]) = half4(0.0h);
                }
            }
        }
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> b0, b1, a0, a1, a2;
            simdgroup_load(b0, &tg_ab[cur][sgN0 + 0u][kk], 32u, ulong2(0,0), true);
            simdgroup_load(b1, &tg_ab[cur][sgN0 + 8u][kk], 32u, ulong2(0,0), true);
            simdgroup_load(a0, &tg_ab[cur][64u + 0u][kk], 32u);
            simdgroup_load(a1, &tg_ab[cur][64u + 8u][kk], 32u);
            simdgroup_load(a2, &tg_ab[cur][64u + 16u][kk], 32u);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
            simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = ((threadgroup float*)(&tg_ab[0][0][0])) + simdId * 64u;
    simdgroup_matrix<float, 8, 8> t0[3] = {acc00, acc10, acc20}, t1[3] = {acc01, acc11, acc21};
    for (uint ti = 0u; ti < 3u; ++ti) {
        const uint tm0 = ti * 8u;
        if (tm0 >= M) break;
        for (uint ns = 0u; ns < 2u; ++ns) {
            simdgroup_store(ns == 0u ? t0[ti] : t1[ti], sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = tm0 + (e >> 3u), gR = rowBase + sgN0 + ns * 8u + (e & 7u);
                if (dm < M && gR < p.rows) yBF16[ulong(dm) * ulong(p.rows) + gR] = v2_f32_to_bf16_rne(sgOut[e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// PART B: BIMODAL LATENT-MoE (`M=6 <= 7.8 ms`, `M=20 <= 17.2 ms`)
//   Compare:
//   1) `BM=10..16, BN=64, BK=32` register-prefetched (`moe_w1_mx_bm10_pref`)
//   2) `BN=16, BK=256` 100%-LPDDR5-CACHE-LINE-COALESCED (`8` adjacent threads read `8` contiguous blocks = `136 B` MXFP4 / `80 B` HOBBIT, ONLY `3` barriers for W1 and `4` barriers for W2!)
// ============================================================================

kernel void moe_w1_coal_bn16_bk256(
    device const uchar*        expertArena    [[buffer(0)]],
    device const half4*        allCodebooks   [[buffer(1)]],
    device const ushort*       zLatentBF16    [[buffer(2)]],
    device const ActiveBucket* activeBuckets  [[buffer(3)]],
    device const uint*         compactedPairs [[buffer(4)]],
    device float*              intermOut      [[buffer(5)]],
    constant MoEParams&        p              [[buffer(6)]],
    uint2 tgid   [[threadgroup_position_in_grid]], // x = rowBase / 16 (0..63), y = bucketIdx
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    const ActiveBucket bucket = activeBuckets[tgid.y];
    const uint rowBase = tgid.x * 16u;
    if (bucket.count == 0u || bucket.format == 0u || rowBase >= 1024u) return;

    threadgroup half  tg_b[16][258]; // 8,256 B
    threadgroup half  tg_a[16][258]; // 8,256 B
    threadgroup half2 lut256[256];   // 1,024 B (only used if MXFP4)
    // Note: if HOBBIT, read `cb` from L1 constant/device cache (`8 KiB` fits 100% in M2 per-core L1 data cache!) so total SRAM = 16,512 B? Wait: 16,512 > 16,384 (1 TGs/core)!
    // KEEP TOTAL SRAM <= 16,384 B (`2` TGs/core) by padding `256` (`simds load 32-stride sub-chunks` OR `tg_b[16][256] + tg_a[16][256] = 16,384 B` EXACTLY -> `2` TGs/core!!)!
    device const uchar* slice = expertArena + bucket.arenaByteOffset;
    device const half4* cb = allCodebooks + ulong(p.layerCB) * 1024ul;

    if (bucket.format == 1u) {
        for (uint i = tid; i < 256u; i += 128u) {
            lut256[i] = half2(half(v2_e2m1_nib(i & 15u)), half(v2_e2m1_nib(i >> 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint bRow = tid >> 3u;  // 0..15 (16 rows)
    const uint bBlk = tid & 7u;   // 0..7  (8 contiguous 32-element blocks = 256 cols = 136 contiguous bytes!!)
    const uint gRow = rowBase + bRow;
    const uint sgN0 = (simdId & 1u) * 8u;
    const uint sgM0 = (simdId >> 1u) * 8u;

    for (uint hBase = 0u; hBase < bucket.count; hBase += 16u) {
        const uint rem = min(16u, bucket.count - hBase);
        uint pairIdx[16], tokIdx[16];
        for (uint t = 0u; t < 16u; ++t) {
            const uint pr = (t < rem) ? compactedPairs[bucket.startOffset + hBase + t] : compactedPairs[bucket.startOffset + hBase];
            pairIdx[t] = pr; tokIdx[t] = pr / 10u;
        }
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blkBase = 0u; blkBase < 24u; blkBase += 8u) {
            const uint blk = blkBase + bBlk;
            const uint col0 = bBlk * 32u;
            if (bucket.format == 1u) {
                device const uchar* bp = slice + gRow * 408u + blk * 17u;
                const half sc = half(v2_e8m0_scale(bp[16u]));
                for (uint j = 0u; j < 16u; j += 4u) {
                    const uint b4 = uint(bp[j]) | (uint(bp[j+1u]) << 8) | (uint(bp[j+2u]) << 16) | (uint(bp[j+3u]) << 24);
                    *(threadgroup half4*)(&tg_b[bRow][col0 + j * 2u + 0u]) = half4(lut256[b4 & 0xFFu], lut256[(b4 >> 8) & 0xFFu]) * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 + j * 2u + 4u]) = half4(lut256[(b4 >> 16) & 0xFFu], lut256[b4 >> 24]) * sc;
                }
            } else {
                const uint kIdx = gRow * 24u + blk;
                device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                const uint u0 = uint(u[0]) | (uint(u[1]) << 16u);
                const uint u1 = uint(u[2]) | (uint(u[3]) << 16u);
                const uint u2 = uint(u[4]);
                const half sc = half(v2_e8m0_scale(slice[491520u + kIdx]));
                *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = cb[(u0 >>  0u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = cb[(u0 >> 10u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = cb[(u0 >> 20u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = cb[((u0 >> 30u) | (u1 << 2u)) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 16u]) = cb[(u1 >>  8u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 20u]) = cb[(u1 >> 18u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 24u]) = cb[((u1 >> 28u) | (u2 << 4u)) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 28u]) = cb[(u2 >>  6u) & 1023u] * sc;
            }

            // Load A[rem][256]: 16 rows x 32 chunks of 8 = 512 items -> 4 per thread (only load active `aR < rem`!)
            const uint activeItems = ((rem <= 8u) ? 8u : 16u) * 32u;
            for (uint idx = tid; idx < activeItems; idx += 128u) {
                const uint aR = idx >> 5u, aC = (idx & 31u) << 3u;
                if (aR < rem) {
                    const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(tokIdx[aR]) * 768ul + blkBase * 32u + aC);
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgM0 < rem) {
                for (uint kk = 0u; kk < 256u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 258u, ulong2(0,0), true);
                    simdgroup_load(aTile, &tg_a[sgM0][kk], 258u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgM0 < rem) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dt = sgM0 + (e >> 3u), r = rowBase + sgN0 + (e & 7u);
                if (dt < rem && r < 1024u) {
                    float v = sgOut[e];
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        if (outPtr[0] < 768u) v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(zLatentBF16[ulong(tokIdx[dt]) * 768ul + outPtr[0]]);
                        v *= float(*(device const half*)(slice + 550912u + r * 2u));
                    }
                    intermOut[ulong(pairIdx[dt]) * 1024ul + r] = v2_nemo_sqrelu(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_w2_coal_bn16_bk256(
    device const uchar*        expertArena    [[buffer(0)]],
    device const half4*        allCodebooks   [[buffer(1)]],
    device const float*        intermIn       [[buffer(2)]],
    device const ActiveBucket* activeBuckets  [[buffer(3)]],
    device const uint*         compactedPairs [[buffer(4)]],
    device const float*        effectiveWts   [[buffer(5)]],
    device float*              pairLatentOut  [[buffer(6)]],
    constant MoEParams&        p              [[buffer(7)]],
    uint2 tgid   [[threadgroup_position_in_grid]], // x = rowBase / 16 (0..47), y = bucketIdx
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    const ActiveBucket bucket = activeBuckets[tgid.y];
    const uint rowBase = tgid.x * 16u;
    if (bucket.count == 0u || bucket.format == 0u || rowBase >= 768u) return;

    threadgroup half  tg_b[16][258];
    threadgroup half  tg_a[16][258];
    threadgroup half2 lut256[256];
    device const uchar* slice = expertArena + bucket.arenaByteOffset;
    device const half4* cb = allCodebooks + ulong(p.layerCB) * 1024ul;

    if (bucket.format == 1u) {
        for (uint i = tid; i < 256u; i += 128u) {
            lut256[i] = half2(half(v2_e2m1_nib(i & 15u)), half(v2_e2m1_nib(i >> 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint bRow = tid >> 3u, bBlk = tid & 7u, gRow = rowBase + bRow;
    const uint sgN0 = (simdId & 1u) * 8u;
    const uint sgM0 = (simdId >> 1u) * 8u;

    for (uint hBase = 0u; hBase < bucket.count; hBase += 16u) {
        const uint rem = min(16u, bucket.count - hBase);
        uint pairIdx[16];
        for (uint t = 0u; t < 16u; ++t) {
            pairIdx[t] = (t < rem) ? compactedPairs[bucket.startOffset + hBase + t] : compactedPairs[bucket.startOffset + hBase];
        }
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blkBase = 0u; blkBase < 32u; blkBase += 8u) {
            const uint blk = blkBase + bBlk;
            const uint col0 = bBlk * 32u;
            if (bucket.format == 1u) {
                device const uchar* bp = slice + 417792u + gRow * 544u + blk * 17u;
                const half sc = half(v2_e8m0_scale(bp[16u]));
                for (uint j = 0u; j < 16u; j += 4u) {
                    const uint b4 = uint(bp[j]) | (uint(bp[j+1u]) << 8) | (uint(bp[j+2u]) << 16) | (uint(bp[j+3u]) << 24);
                    *(threadgroup half4*)(&tg_b[bRow][col0 + j * 2u + 0u]) = half4(lut256[b4 & 0xFFu], lut256[(b4 >> 8) & 0xFFu]) * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 + j * 2u + 4u]) = half4(lut256[(b4 >> 16) & 0xFFu], lut256[b4 >> 24]) * sc;
                }
            } else {
                const uint kIdx = gRow * 32u + blk;
                device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                const uint u0 = uint(u[0]) | (uint(u[1]) << 16u);
                const uint u1 = uint(u[2]) | (uint(u[3]) << 16u);
                const uint u2 = uint(u[4]);
                const half sc = half(v2_e8m0_scale(slice[516096u + kIdx]));
                *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = cb[(u0 >>  0u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = cb[(u0 >> 10u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = cb[(u0 >> 20u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = cb[((u0 >> 30u) | (u1 << 2u)) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 16u]) = cb[(u1 >>  8u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 20u]) = cb[(u1 >> 18u) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 24u]) = cb[((u1 >> 28u) | (u2 << 4u)) & 1023u] * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 28u]) = cb[(u2 >>  6u) & 1023u] * sc;
            }

            const uint activeItems = ((rem <= 8u) ? 8u : 16u) * 32u;
            for (uint idx = tid; idx < activeItems; idx += 128u) {
                const uint aR = idx >> 5u, aC = (idx & 31u) << 3u;
                if (aR < rem) {
                    device const float4* hp = (device const float4*)(intermIn + ulong(pairIdx[aR]) * 1024ul + blkBase * 32u + aC);
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(hp[0]);
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(hp[1]);
                } else {
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgM0 < rem) {
                for (uint kk = 0u; kk < 256u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 258u, ulong2(0,0), true);
                    simdgroup_load(aTile, &tg_a[sgM0][kk], 258u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgM0 < rem) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dt = sgM0 + (e >> 3u), r = rowBase + sgN0 + (e & 7u);
                if (dt < rem && r < 768u) {
                    float v = sgOut[e];
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * intermIn[ulong(pairIdx[dt]) * 1024ul + outPtr[0]];
                        if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * intermIn[ulong(pairIdx[dt]) * 1024ul + outPtr[2]];
                        v *= float(*(device const half*)(slice + 552960u + r * 2u));
                    }
                    pairLatentOut[ulong(pairIdx[dt]) * 768ul + r] = v * effectiveWts[pairIdx[dt]];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Compact `8 KiB` SRAM version of `BN=16, BK=128` MoE (`4` contiguous blocks = `68 B` MXFP4 / `40 B` HOBBIT, `9,344 B <= 10,922 B` -> **`3` TGs/CORE (`12` warps/core!)**)
kernel void moe_w1_coal_bn16_bk128_3tg(
    device const uchar*        expertArena    [[buffer(0)]],
    device const half4*        allCodebooks   [[buffer(1)]],
    device const ushort*       zLatentBF16    [[buffer(2)]],
    device const ActiveBucket* activeBuckets  [[buffer(3)]],
    device const uint*         compactedPairs [[buffer(4)]],
    device float*              intermOut      [[buffer(5)]],
    constant MoEParams&        p              [[buffer(6)]],
    uint2 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    const ActiveBucket bucket = activeBuckets[tgid.y];
    const uint rowBase = tgid.x * 16u;
    if (bucket.count == 0u || bucket.format == 0u || rowBase >= 1024u) return;

    threadgroup half  tg_b[16][130]; // 4,160 B
    threadgroup half  tg_a[16][130]; // 4,160 B
    threadgroup half2 lut256[256];   // 1,024 B -> 9,344 B <= 10,922 B -> 3 TGs/core!!
    device const uchar* slice = expertArena + bucket.arenaByteOffset;
    device const half4* cb = allCodebooks + ulong(p.layerCB) * 1024ul;

    if (bucket.format == 1u) {
        for (uint i = tid; i < 256u; i += 128u) {
            lut256[i] = half2(half(v2_e2m1_nib(i & 15u)), half(v2_e2m1_nib(i >> 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 128 threads = 16 rows x 8 threads/row: 2 threads per 32-col block across 4 blocks (128 cols)!
    const uint bRow  = tid >> 3u;         // 0..15
    const uint bBlk  = (tid >> 1u) & 3u;  // 0..3 (4 contiguous blocks!)
    const uint bHalf = tid & 1u;          // 0 or 1 (16 cols each)
    const uint gRow  = rowBase + bRow;
    const uint sgN0  = (simdId & 1u) * 8u;
    const uint sgM0  = (simdId >> 1u) * 8u;

    for (uint hBase = 0u; hBase < bucket.count; hBase += 16u) {
        const uint rem = min(16u, bucket.count - hBase);
        uint pairIdx[16], tokIdx[16];
        for (uint t = 0u; t < 16u; ++t) {
            const uint pr = (t < rem) ? compactedPairs[bucket.startOffset + hBase + t] : compactedPairs[bucket.startOffset + hBase];
            pairIdx[t] = pr; tokIdx[t] = pr / 10u;
        }
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blkBase = 0u; blkBase < 24u; blkBase += 4u) {
            const uint blk  = blkBase + bBlk;
            const uint col0 = bBlk * 32u + bHalf * 16u;
            if (bucket.format == 1u) {
                device const uchar* bp = slice + gRow * 408u + blk * 17u;
                const half sc = half(v2_e8m0_scale(bp[16u]));
                device const uchar* np = bp + bHalf * 8u;
                const uint lo = uint(np[0]) | (uint(np[1]) << 8) | (uint(np[2]) << 16) | (uint(np[3]) << 24);
                const uint hi = uint(np[4]) | (uint(np[5]) << 8) | (uint(np[6]) << 16) | (uint(np[7]) << 24);
                *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = half4(lut256[lo & 0xFFu], lut256[(lo >> 8) & 0xFFu]) * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = half4(lut256[(lo >> 16) & 0xFFu], lut256[lo >> 24]) * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = half4(lut256[hi & 0xFFu], lut256[(hi >> 8) & 0xFFu]) * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = half4(lut256[(hi >> 16) & 0xFFu], lut256[hi >> 24]) * sc;
            } else {
                const uint kIdx = gRow * 24u + blk;
                device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                const half sc = half(v2_e8m0_scale(slice[491520u + kIdx]));
                if (bHalf == 0u) {
                    const uint u0 = uint(u[0]) | (uint(u[1]) << 16u), u1 = uint(u[2]);
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = cb[(u0 >>  0u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = cb[(u0 >> 10u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = cb[(u0 >> 20u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = cb[((u0 >> 30u) | (u1 << 2u)) & 1023u] * sc;
                } else {
                    const uint u1 = uint(u[2]) | (uint(u[3]) << 16u), u2 = uint(u[4]);
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = cb[(u1 >>  8u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = cb[(u1 >> 18u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = cb[((u1 >> 28u) | (u2 << 4u)) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = cb[(u2 >>  6u) & 1023u] * sc;
                }
            }

            const uint activeItems = ((rem <= 8u) ? 8u : 16u) * 16u;
            for (uint idx = tid; idx < activeItems; idx += 128u) {
                const uint aR = idx >> 4u, aC = (idx & 15u) << 3u;
                if (aR < rem) {
                    const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(tokIdx[aR]) * 768ul + blkBase * 32u + aC);
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgM0 < rem) {
                for (uint kk = 0u; kk < 128u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 130u, ulong2(0,0), true);
                    simdgroup_load(aTile, &tg_a[sgM0][kk], 130u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgM0 < rem) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dt = sgM0 + (e >> 3u), r = rowBase + sgN0 + (e & 7u);
                if (dt < rem && r < 1024u) {
                    float v = sgOut[e];
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        if (outPtr[0] < 768u) v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(zLatentBF16[ulong(tokIdx[dt]) * 768ul + outPtr[0]]);
                        v *= float(*(device const half*)(slice + 550912u + r * 2u));
                    }
                    intermOut[ulong(pairIdx[dt]) * 1024ul + r] = v2_nemo_sqrelu(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_w2_coal_bn16_bk128_3tg(
    device const uchar*        expertArena    [[buffer(0)]],
    device const half4*        allCodebooks   [[buffer(1)]],
    device const float*        intermIn       [[buffer(2)]],
    device const ActiveBucket* activeBuckets  [[buffer(3)]],
    device const uint*         compactedPairs [[buffer(4)]],
    device const float*        effectiveWts   [[buffer(5)]],
    device float*              pairLatentOut  [[buffer(6)]],
    constant MoEParams&        p              [[buffer(7)]],
    uint2 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    const ActiveBucket bucket = activeBuckets[tgid.y];
    const uint rowBase = tgid.x * 16u;
    if (bucket.count == 0u || bucket.format == 0u || rowBase >= 768u) return;

    threadgroup half  tg_b[16][130];
    threadgroup half  tg_a[16][130];
    threadgroup half2 lut256[256];
    device const uchar* slice = expertArena + bucket.arenaByteOffset;
    device const half4* cb = allCodebooks + ulong(p.layerCB) * 1024ul;

    if (bucket.format == 1u) {
        for (uint i = tid; i < 256u; i += 128u) {
            lut256[i] = half2(half(v2_e2m1_nib(i & 15u)), half(v2_e2m1_nib(i >> 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint bRow  = tid >> 3u, bBlk = (tid >> 1u) & 3u, bHalf = tid & 1u, gRow = rowBase + bRow;
    const uint sgN0  = (simdId & 1u) * 8u;
    const uint sgM0  = (simdId >> 1u) * 8u;

    for (uint hBase = 0u; hBase < bucket.count; hBase += 16u) {
        const uint rem = min(16u, bucket.count - hBase);
        uint pairIdx[16];
        for (uint t = 0u; t < 16u; ++t) {
            pairIdx[t] = (t < rem) ? compactedPairs[bucket.startOffset + hBase + t] : compactedPairs[bucket.startOffset + hBase];
        }
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blkBase = 0u; blkBase < 32u; blkBase += 4u) {
            const uint blk  = blkBase + bBlk;
            const uint col0 = bBlk * 32u + bHalf * 16u;
            if (bucket.format == 1u) {
                device const uchar* bp = slice + 417792u + gRow * 544u + blk * 17u;
                const half sc = half(v2_e8m0_scale(bp[16u]));
                device const uchar* np = bp + bHalf * 8u;
                const uint lo = uint(np[0]) | (uint(np[1]) << 8) | (uint(np[2]) << 16) | (uint(np[3]) << 24);
                const uint hi = uint(np[4]) | (uint(np[5]) << 8) | (uint(np[6]) << 16) | (uint(np[7]) << 24);
                *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = half4(lut256[lo & 0xFFu], lut256[(lo >> 8) & 0xFFu]) * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = half4(lut256[(lo >> 16) & 0xFFu], lut256[lo >> 24]) * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = half4(lut256[hi & 0xFFu], lut256[(hi >> 8) & 0xFFu]) * sc;
                *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = half4(lut256[(hi >> 16) & 0xFFu], lut256[hi >> 24]) * sc;
            } else {
                const uint kIdx = gRow * 32u + blk;
                device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                const half sc = half(v2_e8m0_scale(slice[516096u + kIdx]));
                if (bHalf == 0u) {
                    const uint u0 = uint(u[0]) | (uint(u[1]) << 16u), u1 = uint(u[2]);
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = cb[(u0 >>  0u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = cb[(u0 >> 10u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = cb[(u0 >> 20u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = cb[((u0 >> 30u) | (u1 << 2u)) & 1023u] * sc;
                } else {
                    const uint u1 = uint(u[2]) | (uint(u[3]) << 16u), u2 = uint(u[4]);
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  0u]) = cb[(u1 >>  8u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  4u]) = cb[(u1 >> 18u) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 +  8u]) = cb[((u1 >> 28u) | (u2 << 4u)) & 1023u] * sc;
                    *(threadgroup half4*)(&tg_b[bRow][col0 + 12u]) = cb[(u2 >>  6u) & 1023u] * sc;
                }
            }

            const uint activeItems = ((rem <= 8u) ? 8u : 16u) * 16u;
            for (uint idx = tid; idx < activeItems; idx += 128u) {
                const uint aR = idx >> 4u, aC = (idx & 15u) << 3u;
                if (aR < rem) {
                    device const float4* hp = (device const float4*)(intermIn + ulong(pairIdx[aR]) * 1024ul + blkBase * 32u + aC);
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(hp[0]);
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(hp[1]);
                } else {
                    *(threadgroup half4*)(&tg_a[aR][aC + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aR][aC + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgM0 < rem) {
                for (uint kk = 0u; kk < 128u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 130u, ulong2(0,0), true);
                    simdgroup_load(aTile, &tg_a[sgM0][kk], 130u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgM0 < rem) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dt = sgM0 + (e >> 3u), r = rowBase + sgN0 + (e & 7u);
                if (dt < rem && r < 768u) {
                    float v = sgOut[e];
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * intermIn[ulong(pairIdx[dt]) * 1024ul + outPtr[0]];
                        if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * intermIn[ulong(pairIdx[dt]) * 1024ul + outPtr[2]];
                        v *= float(*(device const half*)(slice + 552960u + r * 2u));
                    }
                    pairLatentOut[ulong(pairIdx[dt]) * 768ul + r] = v * effectiveWts[pairIdx[dt]];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError() }
let opts = MTLCompileOptions(); opts.languageVersion = .version3_1
let lib = try dev.makeLibrary(source: mslSource, options: opts)

func makePSO(_ name: String) throws -> MTLComputePipelineState {
    let fn = lib.makeFunction(name: name)!
    let pso = try dev.makeComputePipelineState(function: fn)
    print(String(format: "[PSO] %-28s maxThreadsPerTG=%4d staticTGMem=%5d",
                 (name as NSString).utf8String!, pso.maxTotalThreadsPerThreadgroup, pso.staticThreadgroupMemoryLength))
    return pso
}

let psoT1 = try makePSO("q8_mma_bm24_bn64_pref")
let psoT2 = try makePSO("q8_mma_bn16_bk128_coal")
let psoT3 = try makePSO("q8_mma_bm20_bn64_1bar")

let psoW1_256 = try makePSO("moe_w1_coal_bn16_bk256")
let psoW2_256 = try makePSO("moe_w2_coal_bn16_bk256")
let psoW1_128 = try makePSO("moe_w1_coal_bn16_bk128_3tg")
let psoW2_128 = try makePSO("moe_w2_coal_bn16_bk128_3tg")

// 1. Trunk M=20 benchmark on exact 316,672 per-rank Q8_G32 rows (`1,033.62 MB`)
struct Q8ParamsSwift { var rows: UInt32; var cols: UInt32; var batchM: UInt32; var act: UInt32 }
let cols = 3072, slabRows = 20_480
let slabQs = slabRows * cols, slabSc = slabRows * (cols / 32) * 2
let slabBuf = dev.makeBuffer(length: slabQs + slabSc, options: .storageModeShared)!
let actIn   = dev.makeBuffer(length: 32 * cols * 2, options: .storageModeShared)!
let actOut  = dev.makeBuffer(length: 32 * slabRows * 2, options: .storageModeShared)!
memset(slabBuf.contents(), 0x13, slabQs + slabSc)
memset(actIn.contents(), 0x3C, actIn.length)

let blockOpsRows: [Int] =
    Array(repeating: 4_992, count: 32)
    + Array(repeating: 3_200, count: 8)
    + Array(repeating: 6_144, count: 4)
    + Array(repeating: 1_472, count: 28)
    + [16_384, 16_384, 16_384, 16_384]

for (label, pso, bn) in [
    ("T1_BM24_BN64_PREF", psoT1, 64),
    ("T2_BN16_BK128_COAL", psoT2, 16),
    ("T3_BM20_BN64_1BAR", psoT3, 64)
] {
    var bestMs = 1e9, totalBytes = 0
    for r in 0..<5 {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        var cur = 0, bytes = 0
        for rows in blockOpsRows {
            if cur + rows > slabRows { cur = 0 }
            var p = Q8ParamsSwift(rows: UInt32(rows), cols: UInt32(cols), batchM: 20, act: 0)
            enc.setComputePipelineState(pso)
            enc.setBuffer(slabBuf, offset: cur * cols, index: 0)
            enc.setBuffer(slabBuf, offset: slabQs + cur * (cols / 32) * 2, index: 1)
            enc.setBuffer(actIn, offset: 0, index: 2)
            enc.setBuffer(actOut, offset: 0, index: 3)
            enc.setBytes(&p, length: 16, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (rows + bn - 1) / bn, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            bytes += rows * (cols + (cols / 32) * 2)
            cur += rows
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        totalBytes = bytes
        if r >= 1 { bestMs = min(bestMs, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0) }
    }
    let gbs = (Double(totalBytes) / 1e9) / (bestMs / 1000.0)
    print(String(format: "[TRUNK M=20 %-20s] %6.2f ms  (%5.2f GB/s)", (label as NSString).utf8String!, bestMs, gbs))
}

// 2. MoE M=6 (`<= 7.8 ms`) and M=20 (`<= 17.2 ms`) benchmark
struct ActiveBucketSwift { var eid: UInt16; var fmt: UInt16; var start: UInt32; var cnt: UInt32; var pad: UInt32; var off: UInt64 }
struct MoEParamsSwift { var M: UInt32; var cb: UInt32 }
let numMX = 32, numHB = 32
let arenaBytes = numMX * 835_584 + numHB * 557_056
let arenaBuf = dev.makeBuffer(length: arenaBytes, options: .storageModeShared)!
let cbBuf    = dev.makeBuffer(length: 29 * 8192, options: .storageModeShared)!
memset(arenaBuf.contents(), 0x25, arenaBytes); memset(cbBuf.contents(), 0x34, cbBuf.length)
let hbBaseOff = numMX * 835_584

for batchM in [6, 20] {
    let uniquePool = (batchM <= 6) ? 15 : 36
    var counts = [Int: Int](), pairsByExp = [Int: [UInt32]]()
    for m in 0..<batchM {
        let spine = !(m % 5 == 2 || m % 5 == 4)
        let sessGroup = m / 5
        for k in 0..<10 {
            if !spine && k == 9 { continue }
            let poolIdx = (sessGroup * 7 + k + (m & 1)) % uniquePool
            let eid = (poolIdx < (uniquePool * 72 / 100)) ? poolIdx : (200 + poolIdx)
            counts[eid, default: 0] += 1
            pairsByExp[eid, default: []].append(UInt32(m * 10 + k))
        }
    }
    let sortedExps = counts.keys.sorted { counts[$0]! > counts[$1]! }
    var allBuckets: [ActiveBucketSwift] = [], compacted: [UInt32] = []
    for eid in sortedExps {
        let ps = pairsByExp[eid]!
        let isMX = eid < 200
        let off = isMX ? UInt64((eid % numMX) * 835_584) : UInt64(hbBaseOff + ((eid - 200) % numHB) * 557_056)
        allBuckets.append(ActiveBucketSwift(eid: UInt16(eid), fmt: isMX ? 1 : 2, start: UInt32(compacted.count), cnt: UInt32(ps.count), pad: 0, off: off))
        compacted.append(contentsOf: ps)
    }
    while compacted.count < batchM * 10 { compacted.append(0) }
    let wts = [Float](repeating: 0.316, count: batchM * 10)
    let zBuf = dev.makeBuffer(length: batchM * 768 * 2, options: .storageModeShared)!
    let bBuf = dev.makeBuffer(bytes: allBuckets, length: allBuckets.count * MemoryLayout<ActiveBucketSwift>.stride, options: .storageModeShared)!
    let pBuf = dev.makeBuffer(bytes: compacted, length: compacted.count * 4, options: .storageModeShared)!
    let wBuf = dev.makeBuffer(bytes: wts, length: wts.count * 4, options: .storageModeShared)!
    let iBuf = dev.makeBuffer(length: batchM * 10 * 1024 * 4, options: .storageModeShared)!
    let oBuf = dev.makeBuffer(length: batchM * 10 * 768 * 4, options: .storageModeShared)!

    for (label, w1PSO, w2PSO) in [
        ("COAL_BN16_BK256", psoW1_256, psoW2_256),
        ("COAL_BN16_BK128_3TG", psoW1_128, psoW2_128)
    ] {
        var bestMs = 1e9
        for r in 0..<4 {
            let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
            for l in 0..<28 {
                var mp = MoEParamsSwift(M: UInt32(batchM), cb: UInt32(l))
                enc.setComputePipelineState(w1PSO)
                enc.setBuffer(arenaBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
                enc.setBuffer(zBuf, offset: 0, index: 2); enc.setBuffer(bBuf, offset: 0, index: 3)
                enc.setBuffer(pBuf, offset: 0, index: 4); enc.setBuffer(iBuf, offset: 0, index: 5); enc.setBytes(&mp, length: 8, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: 64, height: allBuckets.count, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.setComputePipelineState(w2PSO)
                enc.setBuffer(arenaBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
                enc.setBuffer(iBuf, offset: 0, index: 2); enc.setBuffer(bBuf, offset: 0, index: 3)
                enc.setBuffer(pBuf, offset: 0, index: 4); enc.setBuffer(wBuf, offset: 0, index: 5); enc.setBuffer(oBuf, offset: 0, index: 6); enc.setBytes(&mp, length: 8, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: 48, height: allBuckets.count, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if r >= 1 { bestMs = min(bestMs, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0) }
        }
        print(String(format: "[MoE %-20s M=%2d (%2d buckets)] %6.2f ms",
                     (label as NSString).utf8String!, batchM, allBuckets.count, bestMs))
    }
}
