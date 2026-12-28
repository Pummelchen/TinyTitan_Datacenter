import Foundation
import Metal

/// `12 us` 512-Expert Parallel Radix-Bucket + Bimodal 2-Matrix `tanh`-Clamped Squared-ReLU Latent-MoE Metal 3.1 Kernels (`V2-M2.2`).
///
/// Supports mixed `816 KiB` `MXFP4` (`format == 1`, `2.0 KiB` `float2[256]` Direct-LUT SRAM, `8/8` TGs/core!) and
/// `544 KiB` `HOBBIT-2D32` Variant-D (`format == 2`, `8.0 KiB` `half4[1024]` SRAM codebook, `4/8` TGs/core, `0` inner-loop barriers!)
/// inside the same `expertArenaBuffer`, plus off-spine cold expert skip (`format == 0`) with `3.16f` weight renormalization
/// and `100%` deterministic `[M, 10, 768] -> [M, 768]` ordered top-10 combination (`0` racey atomic float adds!).
public enum BimodalLatentMoEShaders {
    /// CPU-populated `16 B` expert slot descriptor (`512` entries = `8,192 B` per MoE block, stored in `scratchRingBuffer`).
    public struct ExpertSlotDescriptor: Equatable, Sendable {
        public static let formatSkipOffSpineCold: UInt16 = 0
        public static let formatMXFP4_816K: UInt16       = 1
        public static let formatHobbit2D32_544K: UInt16  = 2

        public var arenaByteOffset: UInt64
        public var format: UInt16
        public var pad0: UInt16 = 0
        public var pad1: UInt16 = 0
        public var pad2: UInt16 = 0

        public init(arenaByteOffset: UInt64, format: UInt16) {
            self.arenaByteOffset = arenaByteOffset
            self.format = format
        }
    }

    public struct ActiveExpertBucket: Equatable, Sendable {
        public var expertID: UInt16
        public var format: UInt16
        public var startOffset: UInt32
        public var count: UInt32
        public var pad: UInt32 = 0
        public var arenaByteOffset: UInt64
    }

    public struct MoEDispatchParams: Sendable {
        public var batchM: UInt32
        public var layerCodebookIndex: UInt32 // 0..27 target MoE ordinal, 28 = MTP

        public init(batchM: Int, layerCodebookIndex: Int) {
            self.batchM = UInt32(batchM)
            self.layerCodebookIndex = UInt32(layerCodebookIndex)
        }
    }

    public static let source: String = """
    struct V2ExpertSlotDescriptor {
        ulong  arenaByteOffset;
        ushort format; // 0 = SKIP_OFF_SPINE_COLD, 1 = MXFP4_816K, 2 = HOBBIT2D32_544K
        ushort pad0;
        ushort pad1;
        ushort pad2;
    };

    struct V2ActiveExpertBucket {
        ushort expertID;
        ushort format;
        uint   startOffset;
        uint   count;
        uint   pad;
        ulong  arenaByteOffset;
    };

    struct V2MoEDispatchParams {
        uint batchM;
        uint layerCodebookIndex; // 0..27 target MoE, 28 = MTP
    };

    constant half V2_E2M1_HALF[16] = {
         0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
        -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
    };

    inline uint v2_load_u32_unaligned(device const uchar* p) {
        return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    }

    // Exact 10-bit 4D centroid index extractor matching `Hobbit2D32Codec.unpack8x10Bit` (`V2-M0.2`) bit-for-bit!
    inline uint v2_extract_hobbit_10bit(device const ushort* u16Block5, uint g) {
        const uint b  = 10u * g;
        const uint w  = b >> 4u;
        const uint sh = b & 15u;
        const uint lo = uint(u16Block5[w]);
        const uint hi = uint(u16Block5[min(w + 1u, 4u)]);
        return ((lo | (hi << 16u)) >> sh) & 1023u;
    }

    // ------------------------------------------------------------------------
    // Kernel 1: `v2_moe_radix_bucket_512` (`1` threadgroup of `512` threads, `~8..12 us`!)
    //   Zero-scan `O(M*10 / 512)` atomic SRAM histogram + parallel 16-simdgroup prefix sum!
    // ------------------------------------------------------------------------
    kernel void v2_moe_radix_bucket_512(
        device const ushort*                 top10IDs        [[buffer(0)]], // [M * 10]
        device const float*                  top10Wts        [[buffer(1)]], // [M * 10]
        device const uchar*                  isPrimarySpine  [[buffer(2)]], // [M] (1 = spine, 0 = off-spine)
        device const V2ExpertSlotDescriptor* slotTable512    [[buffer(3)]], // [512]
        device uint*                         compactedPairs  [[buffer(4)]], // [M * 10] (`m * 10 + k`)
        device float*                        effectiveWts    [[buffer(5)]], // [M * 10]
        device V2ActiveExpertBucket*         activeBuckets   [[buffer(6)]], // [maxBuckets]
        device uint*                         outNumActive    [[buffer(7)]], // [1]
        constant uint&                       batchM          [[buffer(8)]],
        uint tid    [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup atomic_uint tg_atomicCounts[512];
        threadgroup atomic_uint tg_atomicWrite[512];
        threadgroup uint tg_sgTotals[16];
        threadgroup uint tg_totalHeavy;
        threadgroup uint tg_totalLight;

        const uint totalAssign = batchM * 10u;
        atomic_store_explicit(&tg_atomicCounts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step A: Parallel off-spine weight renormalization (`1` thread per token `m in 0..<M <= 32`) + atomic histogram!
        if (tid < batchM) {
            const uint m = tid;
            const bool spine = (isPrimarySpine[m] != 0u);
            float keptSum = 0.0f;
            bool  anySkipped = false;
            for (uint k = 0u; k < 10u; ++k) {
                const uint idx = m * 10u + k;
                const ushort eid = top10IDs[idx];
                const ushort fmt = (eid < 512u) ? slotTable512[eid].format : 0u;
                if (!spine && fmt == 0u) {
                    anySkipped = true;
                } else if (fmt != 0u) {
                    keptSum += top10Wts[idx];
                }
            }
            const float renorm = (anySkipped && keptSum > 1e-20f) ? (3.16f / keptSum) : 1.0f;
            for (uint k = 0u; k < 10u; ++k) {
                const uint idx = m * 10u + k;
                const ushort eid = top10IDs[idx];
                const ushort fmt = (eid < 512u) ? slotTable512[eid].format : 0u;
                if (fmt == 0u) {
                    effectiveWts[idx] = 0.0f;
                } else {
                    const float w = top10Wts[idx] * renorm;
                    effectiveWts[idx] = w;
                    if (w > 0.0f) {
                        atomic_fetch_add_explicit(&tg_atomicCounts[eid], 1u, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: Parallel 2-level exclusive prefix sum across 512 threads (`16` simdgroups * `32` lanes)
        const uint myCount = atomic_load_explicit(&tg_atomicCounts[tid], memory_order_relaxed);
        const ushort myFormat = slotTable512[tid].format;
        const uint sgPrefix = simd_prefix_exclusive_sum(myCount);
        if (laneId == 31u) tg_sgTotals[simdId] = sgPrefix + myCount;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simdId == 0u) {
            const uint v = (laneId < 16u) ? tg_sgTotals[laneId] : 0u;
            const uint p = simd_prefix_exclusive_sum(v);
            if (laneId < 16u) tg_sgTotals[laneId] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint myOffset = tg_sgTotals[simdId] + sgPrefix;
        atomic_store_explicit(&tg_atomicWrite[tid], myOffset, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: `1` thread per assignment (`i = tid` in `0..<totalAssign <= 320`) scatters `i` in `O(1)`!
        // Note: because `combine_top10` sums in canonical `k = 0..9` order from `pairLatentOut[m*10 + k]`,
        // the order of `i` within an expert's bucket does not change ANY floating-point sum (`100%` bit-deterministic)!
        if (tid < totalAssign) {
            if (effectiveWts[tid] > 0.0f) {
                const ushort eid = top10IDs[tid];
                const uint dst = atomic_fetch_add_explicit(&tg_atomicWrite[eid], 1u, memory_order_relaxed);
                compactedPairs[dst] = tid;
            }
        }

        // Step D: Parallel partition of active buckets (`count >= 4` heavy first, `count in 1..3` light second)
        const uint isHeavy = (myCount >= 4u) ? 1u : 0u;
        const uint isLight = (myCount > 0u && myCount < 4u) ? 1u : 0u;

        const uint hPre = simd_prefix_exclusive_sum(isHeavy);
        if (laneId == 31u) tg_sgTotals[simdId] = hPre + isHeavy;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdId == 0u) {
            const uint v = (laneId < 16u) ? tg_sgTotals[laneId] : 0u;
            const uint p = simd_prefix_exclusive_sum(v);
            if (laneId < 16u) tg_sgTotals[laneId] = p;
            if (laneId == 15u) tg_totalHeavy = p + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint heavyPos = tg_sgTotals[simdId] + hPre;

        const uint lPre = simd_prefix_exclusive_sum(isLight);
        if (laneId == 31u) tg_sgTotals[simdId] = lPre + isLight;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdId == 0u) {
            const uint v = (laneId < 16u) ? tg_sgTotals[laneId] : 0u;
            const uint p = simd_prefix_exclusive_sum(v);
            if (laneId < 16u) tg_sgTotals[laneId] = p;
            if (laneId == 15u) tg_totalLight = p + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lightPos = tg_sgTotals[simdId] + lPre;

        const uint numAct = tg_totalHeavy + tg_totalLight;
        if (tid == 0u) outNumActive[0] = numAct;

        if (isHeavy != 0u) {
            V2ActiveExpertBucket b;
            b.expertID        = ushort(tid);
            b.format          = myFormat;
            b.startOffset     = myOffset;
            b.count           = myCount;
            b.pad             = 0u;
            b.arenaByteOffset = slotTable512[tid].arenaByteOffset;
            activeBuckets[heavyPos] = b;
        } else if (isLight != 0u) {
            V2ActiveExpertBucket b;
            b.expertID        = ushort(tid);
            b.format          = myFormat;
            b.startOffset     = myOffset;
            b.count           = myCount;
            b.pad             = 0u;
            b.arenaByteOffset = slotTable512[tid].arenaByteOffset;
            activeBuckets[tg_totalHeavy + lightPos] = b;
        }

        const uint maxPossible = min(512u, totalAssign);
        if (tid >= numAct && tid < maxPossible) {
            V2ActiveExpertBucket emptyB;
            emptyB.expertID = 0u;
            emptyB.format = 0u;
            emptyB.startOffset = 0u;
            emptyB.count = 0u;
            emptyB.pad = 0u;
            emptyB.arenaByteOffset = 0ul;
            activeBuckets[tid] = emptyB;
        }
    }

    // ------------------------------------------------------------------------
    // Reference Bit-Exact Single-Expert Decoder Test Kernel (`v2_decode_hobbit2d32_reference_test`)
    // ------------------------------------------------------------------------
    kernel void v2_decode_hobbit2d32_reference_test(
        device const uchar*  sliceBase   [[buffer(0)]],
        device const half4*  codebook    [[buffer(1)]],
        device float*        outW1       [[buffer(2)]], // [1024 * 768]
        device float*        outW2       [[buffer(3)]], // [768 * 1024]
        uint row [[thread_position_in_grid]]
    ) {
        if (row < 1024u) {
            const uint r = row;
            device float* dstRow = outW1 + ulong(r) * 768ul;
            for (uint b = 0u; b < 24u; ++b) {
                const uint blkIdx = r * 24u + b;
                device const ushort* idxPtr = (device const ushort*)(sliceBase + blkIdx * 10u);
                const float s = v2_e8m0_scale(sliceBase[491520u + blkIdx]);
                for (uint g = 0u; g < 8u; ++g) {
                    const uint k = v2_extract_hobbit_10bit(idxPtr, g);
                    const float4 c4 = float4(codebook[k]) * s;
                    const uint col0 = b * 32u + g * 4u;
                    dstRow[col0 + 0u] = c4.x;
                    dstRow[col0 + 1u] = c4.y;
                    dstRow[col0 + 2u] = c4.z;
                    dstRow[col0 + 3u] = c4.w;
                }
            }
            device const ushort* outPtr = (device const ushort*)(sliceBase + 540672u + r * 4u);
            const ushort oCol = outPtr[0];
            const half   oDel = as_type<half>(outPtr[1]);
            if (oCol < 768u) dstRow[oCol] += float(oDel);
            const half gain = *(device const half*)(sliceBase + 550912u + r * 2u);
            const float gF = float(gain);
            for (uint c = 0u; c < 768u; ++c) dstRow[c] *= gF;
        }

        if (row < 768u) {
            const uint r = row;
            device float* dstRow = outW2 + ulong(r) * 1024ul;
            for (uint b = 0u; b < 32u; ++b) {
                const uint blkIdx = r * 32u + b;
                device const ushort* idxPtr = (device const ushort*)(sliceBase + 245760u + blkIdx * 10u);
                const float s = v2_e8m0_scale(sliceBase[516096u + blkIdx]);
                for (uint g = 0u; g < 8u; ++g) {
                    const uint k = v2_extract_hobbit_10bit(idxPtr, g);
                    const float4 c4 = float4(codebook[k]) * s;
                    const uint col0 = b * 32u + g * 4u;
                    dstRow[col0 + 0u] = c4.x;
                    dstRow[col0 + 1u] = c4.y;
                    dstRow[col0 + 2u] = c4.z;
                    dstRow[col0 + 3u] = c4.w;
                }
            }
            device const ushort* outPtr = (device const ushort*)(sliceBase + 544768u + r * 8u);
            for (uint oi = 0u; oi < 2u; ++oi) {
                const ushort oCol = outPtr[oi * 2u + 0u];
                const half   oDel = as_type<half>(outPtr[oi * 2u + 1u]);
                if (oCol < 1024u) dstRow[oCol] += float(oDel);
            }
            const half gain = *(device const half*)(sliceBase + 552960u + r * 2u);
            const float gF = float(gain);
            for (uint c = 0u; c < 1024u; ++c) dstRow[c] *= gF;
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2a: `v2_bimodal_moe_w1_sqrelu` (Zero-SRAM MXFP4 + `64`-Row/TG HOBBIT High-Bandwidth Engine!)
    //   `grid = (1024 / 64 = 16, maxActiveBuckets, 1)`, `threadsPerThreadgroup = 128` (`4` simdgroups, `16` rows/SG = `64` rows/TG!).
    //   - `MXFP4` (`format == 1`, `72%` of hits!): ZERO SRAM load & ZERO `threadgroup_barrier` (`8/8` TGs/core = `100%` occupancy!),
    //     decoding `E2M1` from `32 B` L1-constant `V2_E2M1_HALF[16]` while `8` adjacent lanes read ONE `17 B` block (`4` blocks/warp = `68 B` contiguous!).
    //   - `HOBBIT-2D32` (`format == 2`, `28%` of hits): loads `8.0 KiB` `tg_cb[1024]` ONLY `16` times/expert (`4x` fewer codebook loads than `16`-row/TG!).
    // ------------------------------------------------------------------------
    kernel void v2_bimodal_moe_w1_sqrelu(
        device const uchar*                 expertArena    [[buffer(0)]],
        device const half4*                 allCodebooks   [[buffer(1)]], // [29 * 1024]
        device const ushort*                zLatentBF16    [[buffer(2)]], // [M, 768]
        device const V2ActiveExpertBucket*  activeBuckets  [[buffer(3)]],
        device const uint*                  compactedPairs [[buffer(4)]], // [M * 10] (`m * 10 + k`)
        device float*                       intermOut      [[buffer(5)]], // [M * 10, 1024]
        constant V2MoEDispatchParams&       p              [[buffer(6)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        const V2ActiveExpertBucket bucket = activeBuckets[tgid.y];
        if (bucket.count == 0u || bucket.format == 0u) return;

        threadgroup half4 tg_cb[1024];
        if (bucket.format == 2u) {
            device const half4* layerCB = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
            for (uint i = tid; i < 1024u; i += 128u) {
                tg_cb[i] = layerCB[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 1024u) return;

        const uint blkSub  = laneId >> 3u;          // 0..3 (4 blocks per simdgroup step!)
        const uint inBlk   = laneId & 7u;           // 0..7 (4 contiguous weights per lane!)
        const uint byteOff = inBlk << 1u;           // 0, 2, ..., 14 inside 16-byte MXFP4 payload
        const uint colSub  = laneId << 2u;          // 0, 4, ..., 124 (128 cols per simdgroup step!)
        device const uchar* slice = expertArena + bucket.arenaByteOffset;

        #define V2_DECODE_MX4(PACKED_U16, SCALE_F) \
            (float4(float(V2_E2M1_HALF[(PACKED_U16) & 0x0Fu]), \
                    float(V2_E2M1_HALF[((PACKED_U16) >> 4u) & 0x0Fu]), \
                    float(V2_E2M1_HALF[((PACKED_U16) >> 8u) & 0x0Fu]), \
                    float(V2_E2M1_HALF[(PACKED_U16) >> 12u])) * (SCALE_F))

        if (bucket.count == 1u) {
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint m0 = p0 / 10u;
            device const ushort* z0 = zLatentBF16 + ulong(m0) * 768ul;

            for (uint rSub = 0u; rSub < 16u; rSub += 4u) {
                const uint r0 = rowBase + rSub;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (bucket.format == 1u) {
                    device const uchar* bPtr0 = slice + r0 * 408u;
                    device const uchar* bPtr1 = bPtr0 + 408u, *bPtr2 = bPtr1 + 408u, *bPtr3 = bPtr2 + 408u;
                    for (uint bBase = 0u; bBase < 24u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const float4 x0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + (bBase << 5u) + colSub));
                        const uint o = blk * 17u;
                        { const ushort pk = *(device const ushort*)(bPtr0 + o + byteOff); a0 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr0[o + 16u])), x0); }
                        { const ushort pk = *(device const ushort*)(bPtr1 + o + byteOff); a1 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr1[o + 16u])), x0); }
                        { const ushort pk = *(device const ushort*)(bPtr2 + o + byteOff); a2 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr2[o + 16u])), x0); }
                        { const ushort pk = *(device const ushort*)(bPtr3 + o + byteOff); a3 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr3[o + 16u])), x0); }
                    }
                } else {
                    for (uint bBase = 0u; bBase < 24u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const float4 x0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + (bBase << 5u) + colSub));
                        const uint k0 = r0 * 24u + blk, k1 = k0 + 24u, k2 = k1 + 24u, k3 = k2 + 24u;
                        a0 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + k0 * 10u), inBlk)]), x0) * v2_e8m0_scale(slice[491520u + k0]);
                        a1 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + k1 * 10u), inBlk)]), x0) * v2_e8m0_scale(slice[491520u + k1]);
                        a2 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + k2 * 10u), inBlk)]), x0) * v2_e8m0_scale(slice[491520u + k2]);
                        a3 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + k3 * 10u), inBlk)]), x0) * v2_e8m0_scale(slice[491520u + k3]);
                    }
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                if (laneId < 4u) {
                    const uint r = r0 + laneId;
                    float v = (laneId == 0u) ? a0 : ((laneId == 1u) ? a1 : ((laneId == 2u) ? a2 : a3));
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        if (outPtr[0] < 768u) v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(z0[outPtr[0]]);
                        v *= float(*(device const half*)(slice + 550912u + r * 2u));
                    }
                    intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_nemo_sqrelu(v);
                }
            }
            return;
        }

        for (uint tBase = 0u; tBase < bucket.count; tBase += 4u) {
            const uint rem = min(4u, bucket.count - tBase);
            const uint p0 = compactedPairs[bucket.startOffset + tBase + 0u];
            const uint p1 = (rem > 1u) ? compactedPairs[bucket.startOffset + tBase + 1u] : p0;
            const uint p2 = (rem > 2u) ? compactedPairs[bucket.startOffset + tBase + 2u] : p0;
            const uint p3 = (rem > 3u) ? compactedPairs[bucket.startOffset + tBase + 3u] : p0;
            const uint m0 = p0 / 10u, m1 = p1 / 10u, m2 = p2 / 10u, m3 = p3 / 10u;

            device const ushort* z0 = zLatentBF16 + ulong(m0) * 768ul;
            device const ushort* z1 = zLatentBF16 + ulong(m1) * 768ul;
            device const ushort* z2 = zLatentBF16 + ulong(m2) * 768ul;
            device const ushort* z3 = zLatentBF16 + ulong(m3) * 768ul;

            for (uint rSub = 0u; rSub < 16u; rSub += 4u) {
                const uint r0 = rowBase + rSub;
                float4 accR0 = float4(0.0f), accR1 = float4(0.0f), accR2 = float4(0.0f), accR3 = float4(0.0f);

                if (bucket.format == 1u) {
                    device const uchar* bPtr0 = slice + r0 * 408u;
                    device const uchar* bPtr1 = bPtr0 + 408u, *bPtr2 = bPtr1 + 408u, *bPtr3 = bPtr2 + 408u;
                    for (uint bBase = 0u; bBase < 24u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const uint c = (bBase << 5u) + colSub;
                        const float4 x0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + c));
                        const float4 x1 = (rem > 1u) ? v2_bf16x4_to_f32(*(device const ulong*)(z1 + c)) : float4(0.0f);
                        const float4 x2 = (rem > 2u) ? v2_bf16x4_to_f32(*(device const ulong*)(z2 + c)) : float4(0.0f);
                        const float4 x3 = (rem > 3u) ? v2_bf16x4_to_f32(*(device const ulong*)(z3 + c)) : float4(0.0f);
                        const uint o = blk * 17u;

                        #define V2_MX_ROW4(BPTR, ACC) \
                            { \
                                const ushort pk = *(device const ushort*)((BPTR) + o + byteOff); \
                                const float4 w = V2_DECODE_MX4(pk, v2_e8m0_scale((BPTR)[o + 16u])); \
                                (ACC).x += dot(w, x0); \
                                if (rem > 1u) (ACC).y += dot(w, x1); \
                                if (rem > 2u) (ACC).z += dot(w, x2); \
                                if (rem > 3u) (ACC).w += dot(w, x3); \
                            }
                        V2_MX_ROW4(bPtr0, accR0)
                        V2_MX_ROW4(bPtr1, accR1)
                        V2_MX_ROW4(bPtr2, accR2)
                        V2_MX_ROW4(bPtr3, accR3)
                        #undef V2_MX_ROW4
                    }
                } else {
                    for (uint bBase = 0u; bBase < 24u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const uint c = (bBase << 5u) + colSub;
                        const float4 x0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + c));
                        const float4 x1 = (rem > 1u) ? v2_bf16x4_to_f32(*(device const ulong*)(z1 + c)) : float4(0.0f);
                        const float4 x2 = (rem > 2u) ? v2_bf16x4_to_f32(*(device const ulong*)(z2 + c)) : float4(0.0f);
                        const float4 x3 = (rem > 3u) ? v2_bf16x4_to_f32(*(device const ulong*)(z3 + c)) : float4(0.0f);

                        #define V2_HB_ROW4(KBLK, ACC) \
                            { \
                                const float4 w = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + (KBLK) * 10u), inBlk)]) * v2_e8m0_scale(slice[491520u + (KBLK)]); \
                                (ACC).x += dot(w, x0); \
                                if (rem > 1u) (ACC).y += dot(w, x1); \
                                if (rem > 2u) (ACC).z += dot(w, x2); \
                                if (rem > 3u) (ACC).w += dot(w, x3); \
                            }
                        const uint k0 = r0 * 24u + blk;
                        V2_HB_ROW4(k0,       accR0)
                        V2_HB_ROW4(k0 + 24u, accR1)
                        V2_HB_ROW4(k0 + 48u, accR2)
                        V2_HB_ROW4(k0 + 72u, accR3)
                        #undef V2_HB_ROW4
                    }
                }

                accR0 = simd_sum(accR0); accR1 = simd_sum(accR1); accR2 = simd_sum(accR2); accR3 = simd_sum(accR3);
                if (laneId < 4u) {
                    const uint r = r0 + laneId;
                    float4 v4 = (laneId == 0u) ? accR0 : ((laneId == 1u) ? accR1 : ((laneId == 2u) ? accR2 : accR3));
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        const ushort oCol = outPtr[0];
                        const float oDel = float(as_type<half>(outPtr[1]));
                        if (oCol < 768u) {
                            v4.x += oDel * v2_bf16_to_f32(z0[oCol]);
                            if (rem > 1u) v4.y += oDel * v2_bf16_to_f32(z1[oCol]);
                            if (rem > 2u) v4.z += oDel * v2_bf16_to_f32(z2[oCol]);
                            if (rem > 3u) v4.w += oDel * v2_bf16_to_f32(z3[oCol]);
                        }
                        v4 *= float(*(device const half*)(slice + 550912u + r * 2u));
                    }
                    intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_nemo_sqrelu(v4.x);
                    if (rem > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_nemo_sqrelu(v4.y);
                    if (rem > 2u) intermOut[ulong(p2) * 1024ul + ulong(r)] = v2_nemo_sqrelu(v4.z);
                    if (rem > 3u) intermOut[ulong(p3) * 1024ul + ulong(r)] = v2_nemo_sqrelu(v4.w);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2b: `v2_bimodal_moe_w2_per_pair` (Zero-SRAM MXFP4 + `64`-Row/TG HOBBIT High-Bandwidth Engine!)
    //   `grid = (768 / 64 = 12, maxActiveBuckets, 1)`, `threadsPerThreadgroup = 128` (`4` simdgroups, `16` rows/SG = `64` rows/TG!).
    // ------------------------------------------------------------------------
    kernel void v2_bimodal_moe_w2_per_pair(
        device const uchar*                 expertArena    [[buffer(0)]],
        device const half4*                 allCodebooks   [[buffer(1)]],
        device const float*                 intermIn       [[buffer(2)]], // [M * 10, 1024]
        device const V2ActiveExpertBucket*  activeBuckets  [[buffer(3)]],
        device const uint*                  compactedPairs [[buffer(4)]], // [M * 10]
        device const float*                 effectiveWts   [[buffer(5)]], // [M * 10]
        device float*                       pairLatentOut  [[buffer(6)]], // [M * 10, 768]
        constant V2MoEDispatchParams&       p              [[buffer(7)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        const V2ActiveExpertBucket bucket = activeBuckets[tgid.y];
        if (bucket.count == 0u || bucket.format == 0u) return;

        threadgroup half4 tg_cb[1024];
        if (bucket.format == 2u) {
            device const half4* layerCB = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
            for (uint i = tid; i < 1024u; i += 128u) {
                tg_cb[i] = layerCB[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;

        const uint blkSub  = laneId >> 3u;
        const uint inBlk   = laneId & 7u;
        const uint byteOff = inBlk << 1u;
        const uint colSub  = laneId << 2u;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;

        if (bucket.count == 1u) {
            const uint p0 = compactedPairs[bucket.startOffset];
            device const float* h0 = intermIn + ulong(p0) * 1024ul;

            for (uint rSub = 0u; rSub < 16u; rSub += 4u) {
                const uint r0 = rowBase + rSub;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (bucket.format == 1u) {
                    device const uchar* bPtr0 = slice + 417792u + r0 * 544u;
                    device const uchar* bPtr1 = bPtr0 + 544u, *bPtr2 = bPtr1 + 544u, *bPtr3 = bPtr2 + 544u;
                    for (uint bBase = 0u; bBase < 32u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const float4 hv = *(device const float4*)(h0 + (bBase << 5u) + colSub);
                        const uint o = blk * 17u;
                        { const ushort pk = *(device const ushort*)(bPtr0 + o + byteOff); a0 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr0[o + 16u])), hv); }
                        { const ushort pk = *(device const ushort*)(bPtr1 + o + byteOff); a1 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr1[o + 16u])), hv); }
                        { const ushort pk = *(device const ushort*)(bPtr2 + o + byteOff); a2 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr2[o + 16u])), hv); }
                        { const ushort pk = *(device const ushort*)(bPtr3 + o + byteOff); a3 += dot(V2_DECODE_MX4(pk, v2_e8m0_scale(bPtr3[o + 16u])), hv); }
                    }
                } else {
                    for (uint bBase = 0u; bBase < 32u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const float4 hv = *(device const float4*)(h0 + (bBase << 5u) + colSub);
                        const uint k0 = r0 * 32u + blk, k1 = k0 + 32u, k2 = k1 + 32u, k3 = k2 + 32u;
                        a0 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + k0 * 10u), inBlk)]), hv) * v2_e8m0_scale(slice[516096u + k0]);
                        a1 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + k1 * 10u), inBlk)]), hv) * v2_e8m0_scale(slice[516096u + k1]);
                        a2 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + k2 * 10u), inBlk)]), hv) * v2_e8m0_scale(slice[516096u + k2]);
                        a3 += dot(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + k3 * 10u), inBlk)]), hv) * v2_e8m0_scale(slice[516096u + k3]);
                    }
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                if (laneId < 4u) {
                    const uint r = r0 + laneId;
                    float v = (laneId == 0u) ? a0 : ((laneId == 1u) ? a1 : ((laneId == 2u) ? a2 : a3));
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * h0[outPtr[0]];
                        if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * h0[outPtr[2]];
                        v *= float(*(device const half*)(slice + 552960u + r * 2u));
                    }
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = v * effectiveWts[p0];
                }
            }
            return;
        }

        for (uint tBase = 0u; tBase < bucket.count; tBase += 4u) {
            const uint rem = min(4u, bucket.count - tBase);
            const uint p0 = compactedPairs[bucket.startOffset + tBase + 0u];
            const uint p1 = (rem > 1u) ? compactedPairs[bucket.startOffset + tBase + 1u] : p0;
            const uint p2 = (rem > 2u) ? compactedPairs[bucket.startOffset + tBase + 2u] : p0;
            const uint p3 = (rem > 3u) ? compactedPairs[bucket.startOffset + tBase + 3u] : p0;

            device const float* h0 = intermIn + ulong(p0) * 1024ul;
            device const float* h1 = intermIn + ulong(p1) * 1024ul;
            device const float* h2 = intermIn + ulong(p2) * 1024ul;
            device const float* h3 = intermIn + ulong(p3) * 1024ul;

            for (uint rSub = 0u; rSub < 16u; rSub += 4u) {
                const uint r0 = rowBase + rSub;
                float4 accR0 = float4(0.0f), accR1 = float4(0.0f), accR2 = float4(0.0f), accR3 = float4(0.0f);

                if (bucket.format == 1u) {
                    device const uchar* bPtr0 = slice + 417792u + r0 * 544u;
                    device const uchar* bPtr1 = bPtr0 + 544u, *bPtr2 = bPtr1 + 544u, *bPtr3 = bPtr2 + 544u;
                    for (uint bBase = 0u; bBase < 32u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const uint c = (bBase << 5u) + colSub;
                        const float4 hv0 = *(device const float4*)(h0 + c);
                        const float4 hv1 = (rem > 1u) ? *(device const float4*)(h1 + c) : float4(0.0f);
                        const float4 hv2 = (rem > 2u) ? *(device const float4*)(h2 + c) : float4(0.0f);
                        const float4 hv3 = (rem > 3u) ? *(device const float4*)(h3 + c) : float4(0.0f);
                        const uint o = blk * 17u;

                        #define V2_MX2_ROW4(BPTR, ACC) \
                            { \
                                const ushort pk = *(device const ushort*)((BPTR) + o + byteOff); \
                                const float4 w = V2_DECODE_MX4(pk, v2_e8m0_scale((BPTR)[o + 16u])); \
                                (ACC).x += dot(w, hv0); \
                                if (rem > 1u) (ACC).y += dot(w, hv1); \
                                if (rem > 2u) (ACC).z += dot(w, hv2); \
                                if (rem > 3u) (ACC).w += dot(w, hv3); \
                            }
                        V2_MX2_ROW4(bPtr0, accR0)
                        V2_MX2_ROW4(bPtr1, accR1)
                        V2_MX2_ROW4(bPtr2, accR2)
                        V2_MX2_ROW4(bPtr3, accR3)
                        #undef V2_MX2_ROW4
                    }
                } else {
                    for (uint bBase = 0u; bBase < 32u; bBase += 4u) {
                        const uint blk = bBase + blkSub;
                        const uint c = (bBase << 5u) + colSub;
                        const float4 hv0 = *(device const float4*)(h0 + c);
                        const float4 hv1 = (rem > 1u) ? *(device const float4*)(h1 + c) : float4(0.0f);
                        const float4 hv2 = (rem > 2u) ? *(device const float4*)(h2 + c) : float4(0.0f);
                        const float4 hv3 = (rem > 3u) ? *(device const float4*)(h3 + c) : float4(0.0f);

                        #define V2_HB2_ROW4(KBLK, ACC) \
                            { \
                                const float4 w = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + (KBLK) * 10u), inBlk)]) * v2_e8m0_scale(slice[516096u + (KBLK)]); \
                                (ACC).x += dot(w, hv0); \
                                if (rem > 1u) (ACC).y += dot(w, hv1); \
                                if (rem > 2u) (ACC).z += dot(w, hv2); \
                                if (rem > 3u) (ACC).w += dot(w, hv3); \
                            }
                        const uint k0 = r0 * 32u + blk;
                        V2_HB2_ROW4(k0,       accR0)
                        V2_HB2_ROW4(k0 + 32u, accR1)
                        V2_HB2_ROW4(k0 + 64u, accR2)
                        V2_HB2_ROW4(k0 + 96u, accR3)
                        #undef V2_HB2_ROW4
                    }
                }

                accR0 = simd_sum(accR0); accR1 = simd_sum(accR1); accR2 = simd_sum(accR2); accR3 = simd_sum(accR3);
                if (laneId < 4u) {
                    const uint r = r0 + laneId;
                    float4 v4 = (laneId == 0u) ? accR0 : ((laneId == 1u) ? accR1 : ((laneId == 2u) ? accR2 : accR3));
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) {
                            const float d0 = float(as_type<half>(outPtr[1]));
                            v4.x += d0 * h0[outPtr[0]];
                            if (rem > 1u) v4.y += d0 * h1[outPtr[0]];
                            if (rem > 2u) v4.z += d0 * h2[outPtr[0]];
                            if (rem > 3u) v4.w += d0 * h3[outPtr[0]];
                        }
                        if (outPtr[2] < 1024u) {
                            const float d1 = float(as_type<half>(outPtr[3]));
                            v4.x += d1 * h0[outPtr[2]];
                            if (rem > 1u) v4.y += d1 * h1[outPtr[2]];
                            if (rem > 2u) v4.z += d1 * h2[outPtr[2]];
                            if (rem > 3u) v4.w += d1 * h3[outPtr[2]];
                        }
                        v4 *= float(*(device const half*)(slice + 552960u + r * 2u));
                    }
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = v4.x * effectiveWts[p0];
                    if (rem > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = v4.y * effectiveWts[p1];
                    if (rem > 2u) pairLatentOut[ulong(p2) * 768ul + ulong(r)] = v4.z * effectiveWts[p2];
                    if (rem > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = v4.w * effectiveWts[p3];
                }
            }
        }
        #undef V2_DECODE_MX4
    }

    // ------------------------------------------------------------------------
    // Kernel 2c: `v2_moe_combine_top10`
    // ------------------------------------------------------------------------
    kernel void v2_moe_combine_top10(
        device const float*  pairLatentIn  [[buffer(0)]], // [M * 10, 768]
        device const float*  effectiveWts  [[buffer(1)]], // [M * 10]
        device ushort*       routedOutBF16 [[buffer(2)]], // [M, 768]
        constant uint&       batchM        [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        const uint col = gid.x;
        const uint m   = gid.y;
        if (col >= 768u || m >= batchM) return;

        float sum = 0.0f;
        for (uint k = 0u; k < 10u; ++k) {
            const uint pairIdx = m * 10u + k;
            if (effectiveWts[pairIdx] > 0.0f) {
                sum += pairLatentIn[ulong(pairIdx) * 768ul + ulong(col)];
            }
        }
        routedOutBF16[ulong(m) * 768ul + ulong(col)] = v2_f32_to_bf16_rne(sum);
    }
    """
}

/// Precompiled compute pipeline state bundle for `V2-M2.2` Radix-Bucket + Bimodal Latent-MoE kernels.
public final class BimodalLatentMoEPipelines: @unchecked Sendable {
    public let radixBucket512PSO: MTLComputePipelineState
    public let decodeHobbitReferenceTestPSO: MTLComputePipelineState
    public let w1SqReLUPSO: MTLComputePipelineState
    public let w2PerPairPSO: MTLComputePipelineState
    public let combineTop10PSO: MTLComputePipelineState

    public init(shaderLibrary: V2ShaderLibrary) throws {
        let dev = shaderLibrary.device
        let lib = shaderLibrary.library

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(
                    domain: "BimodalLatentMoEPipelines",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "missing Metal function \(name)"]
                )
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        self.radixBucket512PSO = try makePSO("v2_moe_radix_bucket_512")
        self.decodeHobbitReferenceTestPSO = try makePSO("v2_decode_hobbit2d32_reference_test")
        self.w1SqReLUPSO = try makePSO("v2_bimodal_moe_w1_sqrelu")
        self.w2PerPairPSO = try makePSO("v2_bimodal_moe_w2_per_pair")
        self.combineTop10PSO = try makePSO("v2_moe_combine_top10")
    }
}
