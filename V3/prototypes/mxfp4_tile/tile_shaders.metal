// Standalone prototype tile-format MXFP4 routed-expert kernels.
// Compiled together with the unchanged production bootstrap + Bimodal MoE shader source.
// Arithmetic/reduction order is intentionally identical to v2_bimodal_moe_w1_mxfp4_fast /
// v2_bimodal_moe_w2_mxfp4_fast so outputs are bit-exact; only the weight memory layout changes.
//
// Tile artifact (835,584 B, zero padding; same size as raw V2 MXFP4 slice):
//   W1 nibbles [0 ..< 393,216): 768 tiles (32 row-tiles x 24 col-tiles), 512 B/tile
//   W2 nibbles [393,216 ..< 786,432): 768 tiles (24 row-tiles x 32 col-tiles), 512 B/tile
//   W1 scales  [786,432 ..< 811,008): 768 tiles x 32 B (4 tiles = 128 B)
//   W2 scales  [811,008 ..< 835,584): 768 tiles x 32 B (4 tiles = 128 B)
//   tile = rowTile * colTiles + colTile; nibble tile = rowIn*16 B (G32 block/row);
//   scale tile = rowIn byte for that row's G32 block. All plane offsets 128 B aligned.

constant uint PROTO_W1_NIB_OFF   = 0u;
constant uint PROTO_W2_NIB_OFF   = 393216u;
constant uint PROTO_W1_SCALE_OFF = 786432u;
constant uint PROTO_W2_SCALE_OFF = 811008u;
constant uint PROTO_W1_CT        = 24u;
constant uint PROTO_W2_CT        = 32u;
constant uint PROTO_TILE_BYTES   = 512u;
constant uint PROTO_SCALE_STRIDE = 32u;

kernel void proto_tile_w1_mxfp4_fast(
    device const uchar*                 expertArena    [[buffer(0)]],
    device const half4*                 allCodebooks   [[buffer(1)]],
    device const ushort*                zLatentBF16    [[buffer(2)]],
    device const V2ActiveExpertBucket*  activeBuckets  [[buffer(3)]],
    device const uint*                  compactedPairs [[buffer(4)]],
    device float*                       intermOut      [[buffer(5)]],
    constant V2MoEDispatchParams&       p              [[buffer(6)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    (void)allCodebooks;
    (void)p;
    const V2ActiveExpertBucket bucket = activeBuckets[tgid.y];
    if (bucket.count == 0u || bucket.format != 1u) return;

    threadgroup float4 tg_raw[432];
    device const uchar* slice = expertArena + bucket.arenaByteOffset;

    if (bucket.count <= 2u) {
        threadgroup half2*  tg_mxLut = (threadgroup half2*)tg_raw;
        threadgroup ushort* tg_z0    = ((threadgroup ushort*)tg_raw) + 512u;
        threadgroup ushort* tg_z1    = tg_z0 + 768u;
        for (uint i = tid; i < 256u; i += 128u) {
            tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cnt = bucket.count;
        const uint p0  = compactedPairs[bucket.startOffset];
        const uint p1  = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            *(threadgroup ulong*)(tg_z0 + i) = *(device const ulong*)(z0 + i);
            if (cnt > 1u) *(threadgroup ulong*)(tg_z1 + i) = *(device const ulong*)(z1 + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 1024u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float2 acc = float2(0.0f);
            if (r < 1024u) {
                const uint rowTile = r >> 5u;
                const uint rowIn   = r & 31u;
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint tile = rowTile * PROTO_W1_CT + blk;
                    device const uchar* np = slice + PROTO_W1_NIB_OFF + tile * PROTO_TILE_BYTES
                                            + rowIn * 16u + half16 * 8u;
                    const float sc = v2_e8m0_scale(slice[PROTO_W1_SCALE_OFF + tile * PROTO_SCALE_STRIDE + rowIn]);
                    const uint2 pks = *(device const uint2*)np;
                    const uint pk0 = pks.x;
                    const uint pk1 = pks.y;
                    const uint cSub = blk * 32u + half16 * 16u;
                    const float4 u0 = float4(float2(tg_mxLut[pk0 & 255u]), float2(tg_mxLut[(pk0 >> 8u) & 255u]));
                    const float4 u1 = float4(float2(tg_mxLut[(pk0 >> 16u) & 255u]), float2(tg_mxLut[pk0 >> 24u]));
                    const float4 u2 = float4(float2(tg_mxLut[pk1 & 255u]), float2(tg_mxLut[(pk1 >> 8u) & 255u]));
                    const float4 u3 = float4(float2(tg_mxLut[(pk1 >> 16u) & 255u]), float2(tg_mxLut[pk1 >> 24u]));
                    float2 raw;
                    raw.x = dot(u0, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub + 0u)))
                          + dot(u1, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub + 4u)))
                          + dot(u2, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub + 8u)))
                          + dot(u3, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub + 12u)));
                    raw.y = (cnt > 1u)
                          ? (dot(u0, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub + 0u)))
                           + dot(u1, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub + 4u)))
                           + dot(u2, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub + 8u)))
                           + dot(u3, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub + 12u))))
                          : 0.0f;
                    acc = fma(raw, float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 1024u) {
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                if (cnt > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
            }
        }
        return;
    }

    threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;
    threadgroup half*  tg_b64   = ((threadgroup half*)tg_raw) + 512u;
    threadgroup half*  tg_a16m  = tg_b64 + (64u * 36u);
    for (uint i = tid; i < 256u; i += 128u) {
        tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rowBase64 = tgid.x * 64u;
    if (rowBase64 >= 1024u) return;
    const uint bRow64 = tid >> 1u;
    const uint bHalf  = tid & 1u;
    const uint gRow64 = rowBase64 + bRow64;
    const uint sgN0   = simdId * 16u;
    const uint sgRowBase = rowBase64 + sgN0;

    for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
        const uint rem = min(16u, bucket.count - tBase);
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < 24u; ++blk) {
            const uint col0 = bHalf * 16u;
            if (gRow64 < 1024u) {
                const uint rowTile = gRow64 >> 5u;
                const uint rowIn   = gRow64 & 31u;
                const uint tile = rowTile * PROTO_W1_CT + blk;
                device const uchar* np = slice + PROTO_W1_NIB_OFF + tile * PROTO_TILE_BYTES
                                        + rowIn * 16u + bHalf * 8u;
                const half sc = half(v2_e8m0_scale(slice[PROTO_W1_SCALE_OFF + tile * PROTO_SCALE_STRIDE + rowIn]));
                const uint2 pks = *(device const uint2*)np;
                const uint pk0 = pks.x;
                const uint pk1 = pks.y;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 0u])  = half4(tg_mxLut[pk0 & 255u], tg_mxLut[(pk0 >> 8u) & 255u]) * sc;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 4u])  = half4(tg_mxLut[(pk0 >> 16u) & 255u], tg_mxLut[pk0 >> 24u]) * sc;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 8u])  = half4(tg_mxLut[pk1 & 255u], tg_mxLut[(pk1 >> 8u) & 255u]) * sc;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 12u]) = half4(tg_mxLut[(pk1 >> 16u) & 255u], tg_mxLut[pk1 >> 24u]) * sc;
            } else {
                for (uint b = 0u; b < 16u; b += 4u) {
                    *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + b]) = half4(0.0h);
                }
            }
            if (tid < 64u) {
                const uint aRow = tid >> 2u;
                const uint aCol = (tid & 3u) << 3u;
                if (aRow < rem) {
                    const uint tok = compactedPairs[bucket.startOffset + tBase + aRow] / 10u;
                    const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(tok) * 768ul + ulong(blk * 32u + aCol));
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgRowBase < 1024u) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> b0, b1, a0;
                    simdgroup_load(b0, &tg_b64[(sgN0 + 0u) * 36u + kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(b1, &tg_b64[(sgN0 + 8u) * 36u + kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(a0, &tg_a16m[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    if (rem > 8u) {
                        simdgroup_load(a0, &tg_a16m[8u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc10, a0, b0, acc10);
                        simdgroup_multiply_accumulate(acc11, a0, b1, acc11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < 1024u) {
            threadgroup float* sgOut = ((threadgroup float*)(tg_a16m)) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> t0[2] = {acc00, acc10};
            simdgroup_matrix<float, 8, 8> t1[2] = {acc01, acc11};
            for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= rem) break;
                for (uint nSub = 0u; nSub < 2u; ++nSub) {
                    const uint nOff = nSub * 8u;
                    if (sgRowBase + nOff >= 1024u) break;
                    simdgroup_store(nSub == 0u ? t0[tIdx] : t1[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + nOff + (e & 7u);
                        if (dm < rem && gR < 1024u) {
                            const uint pr = compactedPairs[bucket.startOffset + tBase + dm];
                            intermOut[ulong(pr) * 1024ul + ulong(gR)] = v2_moe_nemo_sqrelu(sgOut[e]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void proto_tile_w2_mxfp4_fast(
    device const uchar*                 expertArena    [[buffer(0)]],
    device const half4*                 allCodebooks   [[buffer(1)]],
    device const float*                 intermIn       [[buffer(2)]],
    device const V2ActiveExpertBucket*  activeBuckets  [[buffer(3)]],
    device const uint*                  compactedPairs [[buffer(4)]],
    device const float*                 effectiveWts   [[buffer(5)]],
    device float*                       pairLatentOut  [[buffer(6)]],
    constant V2MoEDispatchParams&       p              [[buffer(7)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  simdId [[simdgroup_index_in_threadgroup]],
    uint  laneId [[thread_index_in_simdgroup]]
) {
    (void)allCodebooks;
    (void)p;
    const V2ActiveExpertBucket bucket = activeBuckets[tgid.y];
    if (bucket.count == 0u || bucket.format != 1u) return;

    threadgroup float4 tg_raw[512];
    device const uchar* slice = expertArena + bucket.arenaByteOffset;

    if (bucket.count <= 4u) {
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        const uint p2 = (cnt > 2u) ? compactedPairs[bucket.startOffset + 2u] : p0;
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p0;
        const uint rowBase = tgid.x * 64u + simdId * 16u;
        const uint rowSub  = laneId >> 4u;
        const uint inRow   = laneId & 15u;
        const uint blkSub  = inRow >> 1u;
        const uint half16  = inRow & 1u;

        if (cnt == 1u) {
            threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;
            threadgroup float* tg_h0    = ((threadgroup float*)tg_raw) + 256u;
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid * 4u; i < 1024u; i += 512u) {
                *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rowBase >= 768u) return;

            for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                const uint r = rowBase + rBase + rowSub;
                float acc = 0.0f;
                if (r < 768u) {
                    const uint rowTile = r >> 5u;
                    const uint rowIn   = r & 31u;
                    for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                        const uint blk = bBase + blkSub;
                        const uint tile = rowTile * PROTO_W2_CT + blk;
                        device const uchar* np = slice + PROTO_W2_NIB_OFF + tile * PROTO_TILE_BYTES
                                                + rowIn * 16u + half16 * 8u;
                        const float sc = v2_e8m0_scale(slice[PROTO_W2_SCALE_OFF + tile * PROTO_SCALE_STRIDE + rowIn]);
                        const uint2 pks = *(device const uint2*)np;
                        const uint pk0 = pks.x;
                        const uint pk1 = pks.y;
                        const uint cSub = blk * 32u + half16 * 16u;
                        const float4 u0 = float4(float2(tg_mxLut[pk0 & 255u]), float2(tg_mxLut[(pk0 >> 8u) & 255u]));
                        const float4 u1 = float4(float2(tg_mxLut[(pk0 >> 16u) & 255u]), float2(tg_mxLut[pk0 >> 24u]));
                        const float4 u2 = float4(float2(tg_mxLut[pk1 & 255u]), float2(tg_mxLut[(pk1 >> 8u) & 255u]));
                        const float4 u3 = float4(float2(tg_mxLut[(pk1 >> 16u) & 255u]), float2(tg_mxLut[pk1 >> 24u]));
                        const float raw = dot(u0, *(threadgroup const float4*)(tg_h0 + cSub + 0u))
                                        + dot(u1, *(threadgroup const float4*)(tg_h0 + cSub + 4u))
                                        + dot(u2, *(threadgroup const float4*)(tg_h0 + cSub + 8u))
                                        + dot(u3, *(threadgroup const float4*)(tg_h0 + cSub + 12u));
                        acc = fma(raw, sc, acc);
                    }
                }
                acc += simd_shuffle_xor(acc, 8u);
                acc += simd_shuffle_xor(acc, 4u);
                acc += simd_shuffle_xor(acc, 2u);
                acc += simd_shuffle_xor(acc, 1u);
                if (inRow == 0u && r < 768u) {
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc * effectiveWts[p0];
                }
            }
        } else if (cnt == 2u) {
            threadgroup float* tg_h0 = (threadgroup float*)tg_raw;
            threadgroup float* tg_h1 = tg_h0 + 1024u;
            for (uint i = tid * 4u; i < 1024u; i += 512u) {
                *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rowBase >= 768u) return;

            for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                const uint r = rowBase + rBase + rowSub;
                float2 acc = float2(0.0f);
                if (r < 768u) {
                    const uint rowTile = r >> 5u;
                    const uint rowIn   = r & 31u;
                    for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                        const uint blk = bBase + blkSub;
                        const uint tile = rowTile * PROTO_W2_CT + blk;
                        device const uchar* np = slice + PROTO_W2_NIB_OFF + tile * PROTO_TILE_BYTES
                                                + rowIn * 16u + half16 * 8u;
                        const float sc = v2_e8m0_scale(slice[PROTO_W2_SCALE_OFF + tile * PROTO_SCALE_STRIDE + rowIn]);
                        const uint2 pks = *(device const uint2*)np;
                        const uint pk0 = pks.x;
                        const uint pk1 = pks.y;
                        const float4 u0 = v2_decode_mx4_fast(ushort(pk0 & 0xFFFFu), 1.0f);
                        const float4 u1 = v2_decode_mx4_fast(ushort(pk0 >> 16u), 1.0f);
                        const float4 u2 = v2_decode_mx4_fast(ushort(pk1 & 0xFFFFu), 1.0f);
                        const float4 u3 = v2_decode_mx4_fast(ushort(pk1 >> 16u), 1.0f);
                        const uint cSub = blk * 32u + half16 * 16u;
                        float2 raw;
                        raw.x = dot(u0, *(threadgroup const float4*)(tg_h0 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h0 + cSub + 4u))
                              + dot(u2, *(threadgroup const float4*)(tg_h0 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h0 + cSub + 12u));
                        raw.y = dot(u0, *(threadgroup const float4*)(tg_h1 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h1 + cSub + 4u))
                              + dot(u2, *(threadgroup const float4*)(tg_h1 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h1 + cSub + 12u));
                        acc = fma(raw, float2(sc), acc);
                    }
                }
                acc += simd_shuffle_xor(acc, 8u);
                acc += simd_shuffle_xor(acc, 4u);
                acc += simd_shuffle_xor(acc, 2u);
                acc += simd_shuffle_xor(acc, 1u);
                if (inRow == 0u && r < 768u) {
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                    pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                }
            }
        } else {
            threadgroup float* tg_h0 = (threadgroup float*)tg_raw;
            threadgroup float* tg_h1 = tg_h0 + 512u;
            threadgroup float* tg_h2 = tg_h1 + 512u;
            threadgroup float* tg_h3 = tg_h2 + 512u;
            if (rowBase >= 768u) return;

            float4 accRows[8];
            for (uint q = 0u; q < 8u; ++q) accRows[q] = float4(0.0f);

            for (uint halfPass = 0u; halfPass < 2u; ++halfPass) {
                const uint colBase512 = halfPass * 512u;
                const uint blkBase16  = halfPass * 16u;
                for (uint i = tid * 4u; i < 512u; i += 512u) {
                    *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(colBase512 + i));
                    *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(colBase512 + i));
                    *(threadgroup float4*)(tg_h2 + i) = *(device const float4*)(intermIn + ulong(p2) * 1024ul + ulong(colBase512 + i));
                    if (cnt > 3u) *(threadgroup float4*)(tg_h3 + i) = *(device const float4*)(intermIn + ulong(p3) * 1024ul + ulong(colBase512 + i));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint q = 0u; q < 8u; ++q) {
                    const uint r = rowBase + q * 2u + rowSub;
                    if (r < 768u) {
                        const uint rowTile = r >> 5u;
                        const uint rowIn   = r & 31u;
                        for (uint bSub = 0u; bSub < 16u; bSub += 8u) {
                            const uint blk = blkBase16 + bSub + blkSub;
                            const uint tile = rowTile * PROTO_W2_CT + blk;
                            device const uchar* np = slice + PROTO_W2_NIB_OFF + tile * PROTO_TILE_BYTES
                                                    + rowIn * 16u + half16 * 8u;
                            const float sc = v2_e8m0_scale(slice[PROTO_W2_SCALE_OFF + tile * PROTO_SCALE_STRIDE + rowIn]);
                            const uint2 pks = *(device const uint2*)np;
                            const uint pk0 = pks.x;
                            const uint pk1 = pks.y;
                            const float4 u0 = v2_decode_mx4_fast(ushort(pk0 & 0xFFFFu), 1.0f);
                            const float4 u1 = v2_decode_mx4_fast(ushort(pk0 >> 16u), 1.0f);
                            const float4 u2 = v2_decode_mx4_fast(ushort(pk1 & 0xFFFFu), 1.0f);
                            const float4 u3 = v2_decode_mx4_fast(ushort(pk1 >> 16u), 1.0f);
                            const uint cSub = (bSub + blkSub) * 32u + half16 * 16u;
                            float4 raw;
                            raw.x = dot(u0, *(threadgroup const float4*)(tg_h0 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h0 + cSub + 4u))
                                  + dot(u2, *(threadgroup const float4*)(tg_h0 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h0 + cSub + 12u));
                            raw.y = dot(u0, *(threadgroup const float4*)(tg_h1 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h1 + cSub + 4u))
                                  + dot(u2, *(threadgroup const float4*)(tg_h1 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h1 + cSub + 12u));
                            raw.z = dot(u0, *(threadgroup const float4*)(tg_h2 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h2 + cSub + 4u))
                                  + dot(u2, *(threadgroup const float4*)(tg_h2 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h2 + cSub + 12u));
                            raw.w = (cnt > 3u)
                                  ? (dot(u0, *(threadgroup const float4*)(tg_h3 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h3 + cSub + 4u))
                                   + dot(u2, *(threadgroup const float4*)(tg_h3 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h3 + cSub + 12u)))
                                  : 0.0f;
                            accRows[q] = fma(raw, float4(sc), accRows[q]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint q = 0u; q < 8u; ++q) {
                const uint r = rowBase + q * 2u + rowSub;
                float4 acc = accRows[q];
                acc += simd_shuffle_xor(acc, 8u);
                acc += simd_shuffle_xor(acc, 4u);
                acc += simd_shuffle_xor(acc, 2u);
                acc += simd_shuffle_xor(acc, 1u);
                if (inRow == 0u && r < 768u) {
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                    pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                    pairLatentOut[ulong(p2) * 768ul + ulong(r)] = acc.z * effectiveWts[p2];
                    if (cnt > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = acc.w * effectiveWts[p3];
                }
            }
        }
        return;
    }

    threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;
    threadgroup half*  tg_b64   = ((threadgroup half*)tg_raw) + 512u;
    threadgroup half*  tg_a16m  = tg_b64 + (64u * 36u);
    for (uint i = tid; i < 256u; i += 128u) {
        tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rowBase64 = tgid.x * 64u;
    if (rowBase64 >= 768u) return;
    const uint bRow64 = tid >> 1u;
    const uint bHalf  = tid & 1u;
    const uint gRow64 = rowBase64 + bRow64;
    const uint sgN0   = simdId * 16u;
    const uint sgRowBase = rowBase64 + sgN0;

    for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
        const uint rem = min(16u, bucket.count - tBase);
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < 32u; ++blk) {
            const uint col0 = bHalf * 16u;
            if (gRow64 < 768u) {
                const uint rowTile = gRow64 >> 5u;
                const uint rowIn   = gRow64 & 31u;
                const uint tile = rowTile * PROTO_W2_CT + blk;
                device const uchar* np = slice + PROTO_W2_NIB_OFF + tile * PROTO_TILE_BYTES
                                        + rowIn * 16u + bHalf * 8u;
                const half sc = half(v2_e8m0_scale(slice[PROTO_W2_SCALE_OFF + tile * PROTO_SCALE_STRIDE + rowIn]));
                const uint2 pks = *(device const uint2*)np;
                const uint pk0 = pks.x;
                const uint pk1 = pks.y;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 0u])  = half4(tg_mxLut[pk0 & 255u], tg_mxLut[(pk0 >> 8u) & 255u]) * sc;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 4u])  = half4(tg_mxLut[(pk0 >> 16u) & 255u], tg_mxLut[pk0 >> 24u]) * sc;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 8u])  = half4(tg_mxLut[pk1 & 255u], tg_mxLut[(pk1 >> 8u) & 255u]) * sc;
                *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + 12u]) = half4(tg_mxLut[(pk1 >> 16u) & 255u], tg_mxLut[pk1 >> 24u]) * sc;
            } else {
                for (uint b = 0u; b < 16u; b += 4u) {
                    *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + b]) = half4(0.0h);
                }
            }
            if (tid < 64u) {
                const uint aRow = tid >> 2u;
                const uint aCol = (tid & 3u) << 3u;
                if (aRow < rem) {
                    const uint pr = compactedPairs[bucket.startOffset + tBase + aRow];
                    device const float4* hPtr = (device const float4*)(intermIn + ulong(pr) * 1024ul + ulong(blk * 32u + aCol));
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 0u]) = half4(hPtr[0]);
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 4u]) = half4(hPtr[1]);
                } else {
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a16m[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgRowBase < 768u) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> b0, b1, a0;
                    simdgroup_load(b0, &tg_b64[(sgN0 + 0u) * 36u + kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(b1, &tg_b64[(sgN0 + 8u) * 36u + kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(a0, &tg_a16m[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    if (rem > 8u) {
                        simdgroup_load(a0, &tg_a16m[8u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc10, a0, b0, acc10);
                        simdgroup_multiply_accumulate(acc11, a0, b1, acc11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < 768u) {
            threadgroup float* sgOut = ((threadgroup float*)(tg_a16m)) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> t0[2] = {acc00, acc10};
            simdgroup_matrix<float, 8, 8> t1[2] = {acc01, acc11};
            for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= rem) break;
                for (uint nSub = 0u; nSub < 2u; ++nSub) {
                    const uint nOff = nSub * 8u;
                    if (sgRowBase + nOff >= 768u) break;
                    simdgroup_store(nSub == 0u ? t0[tIdx] : t1[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + nOff + (e & 7u);
                        if (dm < rem && gR < 768u) {
                            const uint pr = compactedPairs[bucket.startOffset + tBase + dm];
                            pairLatentOut[ulong(pr) * 768ul + ulong(gR)] = sgOut[e] * effectiveWts[pr];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
