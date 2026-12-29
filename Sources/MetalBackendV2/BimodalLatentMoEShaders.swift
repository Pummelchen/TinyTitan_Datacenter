import Foundation
import Metal

/// Target `12 us` 512-Expert Parallel Radix-Bucket + Bimodal 2-Matrix `tanh`-Clamped Squared-ReLU Latent-MoE Metal 3.1 Kernels (`V2-M2.2`).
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

        public init(
            expertID: UInt16 = 0,
            format: UInt16 = 0,
            startOffset: UInt32 = 0,
            count: UInt32 = 0,
            arenaByteOffset: UInt64 = 0
        ) {
            self.expertID = expertID
            self.format = format
            self.startOffset = startOffset
            self.count = count
            self.pad = 0
            self.arenaByteOffset = arenaByteOffset
        }
    }

    public struct MoEDispatchParams: Sendable {
        public var batchM: UInt32
        public var layerCodebookIndex: UInt32 // 0..27 target MoE ordinal, 28 = MTP

        public init(batchM: Int, layerCodebookIndex: Int) {
            precondition(batchM >= 1 && batchM <= 32, "V2 MoE batchM must be in 1...32")
            precondition(layerCodebookIndex >= 0 && layerCodebookIndex < 29, "V2 codebook index must be in 0..<29")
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

    // Keep this helper local to the MoE library.  Q8G32LinearShaders also
    // defines v2_nemo_sqrelu, but BimodalLatentMoEShaders must compile alone.
    inline float v2_moe_nemo_sqrelu(float x) {
        float clamped = 16.0f * precise::tanh(x * 0.0625f);
        float r = fmax(0.0f, clamped);
        return r * r;
    }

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
    // Kernel 1: `v2_moe_radix_bucket_512` (`1` threadgroup of `512` threads; target ~12 us).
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
        device uint*                         outNumActive    [[buffer(7)]], // [2]: active count, error flags
        constant uint&                       batchM          [[buffer(8)]],
        uint tid    [[thread_index_in_threadgroup]],
        uint simdId [[simdgroup_index_in_threadgroup]],
        uint laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup atomic_uint tg_atomicCounts[512];
        threadgroup atomic_uint tg_atomicWrite[512];
        threadgroup atomic_uint tg_error;
        threadgroup uint tg_sgTotals[16];
        threadgroup atomic_uint tg_countBins[321]; // assignment counts are 0...320
        threadgroup uint tg_countStart[321];
        threadgroup uint tg_sortedTotal;

        // The dispatch contract is M = 1..32 (at most 320 assignments).
        // Reject invalid batches instead of silently scattering only the
        // first 512 assignments.  Error bit 1 denotes an invalid batch.
        if (batchM == 0u || batchM > 32u) {
            if (tid == 0u) {
                outNumActive[0] = 0u;
                outNumActive[1] = 1u;
            }
            return;
        }

        const uint totalAssign = batchM * 10u;
        atomic_store_explicit(&tg_atomicCounts[tid], 0u, memory_order_relaxed);
        if (tid == 0u) atomic_store_explicit(&tg_error, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step A: validate routes, renormalize only off-spine cold skips,
        // and build the histogram.  A spine cold route is an error, never a
        // silent weight drop.  Error bits: 2 = invalid ID/format, 4 = spine
        // cold route, 8 = off-spine route with no resident experts.
        if (tid < batchM) {
            const uint m = tid;
            const bool spine = (isPrimarySpine[m] != 0u);
            float keptSum = 0.0f;
            bool anySkipped = false;
            bool invalidRoute = false;
            bool spineCold = false;
            for (uint k = 0u; k < 10u; ++k) {
                const uint idx = m * 10u + k;
                const ushort eid = top10IDs[idx];
                if (eid >= 512u) {
                    invalidRoute = true;
                    continue;
                }
                const ushort fmt = slotTable512[eid].format;
                if (fmt == 0u) {
                    if (spine) spineCold = true;
                    else anySkipped = true;
                } else if (fmt == 1u || fmt == 2u) {
                    keptSum += top10Wts[idx];
                } else {
                    invalidRoute = true;
                }
            }
            const bool emptyOffSpine = anySkipped && keptSum <= 1e-20f;
            if (invalidRoute || spineCold || emptyOffSpine) {
                for (uint k = 0u; k < 10u; ++k) effectiveWts[m * 10u + k] = 0.0f;
                const uint flag = invalidRoute ? 2u : (spineCold ? 4u : 8u);
                atomic_fetch_or_explicit(&tg_error, flag, memory_order_relaxed);
            } else {
                const float renorm = anySkipped ? (3.16f / keptSum) : 1.0f;
                for (uint k = 0u; k < 10u; ++k) {
                    const uint idx = m * 10u + k;
                    const ushort eid = top10IDs[idx];
                    const ushort fmt = slotTable512[eid].format;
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
        }
        // effectiveWts is device memory: a threadgroup-only barrier does not
        // order these writes with the assignment scatter below.
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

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

        // Step D: counting sort by descending bucketCount.
        // The compacted-pair offsets above remain in expert-ID order.  The
        // worklist itself is sorted by count; ties may be emitted in any order
        // because top-10 combination still uses canonical (m,k) order.
        threadgroup_barrier(mem_flags::mem_threadgroup); // finish pair scatter
        if (tid < 321u) atomic_store_explicit(&tg_countBins[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (myCount > 0u) {
            atomic_fetch_add_explicit(&tg_countBins[myCount], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel exclusive scan over the 321 count bins in descending
        // count order.  This is the same two-level 32-lane scan used above,
        // avoiding a serial 321-iteration prefix on one GPU thread.
        uint scanValue = 0u;
        if (tid < 321u) {
            scanValue = atomic_load_explicit(&tg_countBins[320u - tid], memory_order_relaxed);
        }
        const uint scanPrefix = simd_prefix_exclusive_sum(scanValue);
        if (laneId == 31u) tg_sgTotals[simdId] = scanPrefix + scanValue;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdId == 0u) {
            const uint v = (laneId < 16u) ? tg_sgTotals[laneId] : 0u;
            const uint p = simd_prefix_exclusive_sum(v);
            if (laneId < 16u) tg_sgTotals[laneId] = p;
            if (laneId == 15u) tg_sortedTotal = p + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 321u) {
            if (tid == 320u) {
                tg_countStart[0] = 0u;
            } else {
                tg_countStart[320u - tid] = tg_sgTotals[simdId] + scanPrefix;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint numAct = tg_sortedTotal;
        if (tid == 0u) {
            outNumActive[0] = numAct;
            outNumActive[1] = atomic_load_explicit(&tg_error, memory_order_relaxed);
            // Also emit MTLDispatchThreadgroupsIndirectArguments for W1 `(16, numAct, 1)` at `[2..4]`
            // and W2 `(12, numAct, 1)` at `[5..7]` so `dispatchThreadgroups(indirectBuffer:)` launches ZERO empty TGs!
            outNumActive[2] = 16u;
            outNumActive[3] = numAct;
            outNumActive[4] = 1u;
            outNumActive[5] = 12u;
            outNumActive[6] = numAct;
            outNumActive[7] = 1u;
        }
        // Reuse the histogram bins as one shared write cursor per count.
        // A per-expert cursor would make equal-count buckets collide.
        if (tid < 321u) {
            atomic_store_explicit(&tg_countBins[tid], tg_countStart[tid], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (myCount > 0u) {
            const uint dst = atomic_fetch_add_explicit(&tg_countBins[myCount], 1u, memory_order_relaxed);
            V2ActiveExpertBucket b;
            b.expertID        = ushort(tid);
            b.format          = myFormat;
            b.startOffset     = myOffset;
            b.count           = myCount;
            b.pad             = 0u;
            b.arenaByteOffset = slotTable512[tid].arenaByteOffset;
            activeBuckets[dst] = b;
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
        // Publish compactedPairs, effectiveWts, and activeBuckets to the
        // following MoE dispatches as device-memory writes as well.
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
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

    // Pure branchless arithmetic IEEE-754 E2M1 (`0, 0.5, 1, 1.5, 2, 3, 4, 6`, signed bit 3) -> `float4` decoder!
    // Eliminates ALL 4 constant-cache table lookups (`V2_E2M1_HALF[...]`) and bank conflicts across 32 SIMD lanes:
    //   nibble `n`: `sign = (n & 8) ? -1 : +1`, `mag = n & 7`:
    //     mag=0 -> 0.0; mag=1 -> 0.5; mag=2 -> 1.0; mag=3 -> 1.5; mag=4 -> 2.0; mag=5 -> 3.0; mag=6 -> 4.0; mag=7 -> 6.0!
    //   Notice: for `mag in 0..7`, `exp = mag >> 1`:
    //     if `exp == 0`: `val = 0.5f * float(mag & 1)` (`0.0` or `0.5`)
    //     else (`exp in 1..3`): `val = float(1u << (exp - 1u)) * (1.0f + 0.5f * float(mag & 1u))` (`1, 1.5, 2, 3, 4, 6`)!
    inline float v2_e2m1_nibble(uint nib) {
        const uint mag = nib & 7u;
        const uint e = mag >> 1u;
        const float base = (e == 0u) ? (0.5f * float(mag)) : (float(1u << (e - 1u)) * (1.0f + 0.5f * float(mag & 1u)));
        return ((nib & 8u) != 0u) ? -base : base;
    }

    inline float4 v2_decode_mx4_fast(ushort pk, float scale) {
        return float4(
            v2_e2m1_nibble(uint(pk) & 15u),
            v2_e2m1_nibble((uint(pk) >> 4u) & 15u),
            v2_e2m1_nibble((uint(pk) >> 8u) & 15u),
            v2_e2m1_nibble(uint(pk) >> 12u)
        ) * scale;
    }

    // ------------------------------------------------------------------------
    // Kernel 2a: `v2_bimodal_moe_w1_sqrelu` (`BN=32` `simdgroup_matrix` MMA for `count >= 3`,
    //            Zero-L1-Miss `4`-row/SG SIMD-Dot for `count <= 2`!).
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
        if (bucket.count == 0u || bucket.format == 0u || bucket.format > 2u) return;
        if (bucket.format == 2u && p.layerCodebookIndex >= 29u) return;

        threadgroup half4  tg_cb[1024];        // 8,192 B
        threadgroup float4 tg_a_storage[108];  // 1,728 B
        threadgroup half   tg_b_mma[32][36];   // 2,304 B -> total = 12,224 B (`2` TGs/core, `0` spill!)

        if (bucket.format == 2u) {
            device const half4* layerCB = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
            for (uint i = tid; i < 1024u; i += 128u) {
                tg_cb[i] = layerCB[i];
            }
        }

        device const uchar* slice = expertArena + bucket.arenaByteOffset;

        if (bucket.count <= 2u) {
            threadgroup ushort* tg_z0 = (threadgroup ushort*)tg_a_storage;
            threadgroup ushort* tg_z1 = (threadgroup ushort*)(&tg_b_mma[0][0]);
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (bucket.count > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
            device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
            for (uint i = tid * 4u; i < 768u; i += 512u) {
                *(threadgroup ulong*)(tg_z0 + i) = *(device const ulong*)(z0 + i);
                if (bucket.count > 1u) *(threadgroup ulong*)(tg_z1 + i) = *(device const ulong*)(z1 + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint rowBase = tgid.x * 64u + simdId * 16u;
            if (rowBase >= 1024u) return;
            const uint blkSub  = laneId >> 3u;
            const uint inBlk   = laneId & 7u;
            const uint byteOff = inBlk << 1u;
            const uint colSub  = laneId << 2u;

            for (uint rSub = 0u; rSub < 16u; rSub += 4u) {
                const uint r0 = rowBase + rSub;
                float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
                for (uint bBase = 0u; bBase < 24u; bBase += 4u) {
                    const uint blk = bBase + blkSub;
                    const uint c = (bBase << 5u) + colSub;
                    float4 w0, w1, w2, w3;
                    if (bucket.format == 1u) {
                        device const uchar* bPtr0 = slice + r0 * 408u;
                        device const uchar* bPtr1 = bPtr0 + 408u, *bPtr2 = bPtr1 + 408u, *bPtr3 = bPtr2 + 408u;
                        const uint o = blk * 17u;
                        w0 = v2_decode_mx4_fast(*(device const ushort*)(bPtr0 + o + byteOff), v2_e8m0_scale(bPtr0[o + 16u]));
                        w1 = v2_decode_mx4_fast(*(device const ushort*)(bPtr1 + o + byteOff), v2_e8m0_scale(bPtr1[o + 16u]));
                        w2 = v2_decode_mx4_fast(*(device const ushort*)(bPtr2 + o + byteOff), v2_e8m0_scale(bPtr2[o + 16u]));
                        w3 = v2_decode_mx4_fast(*(device const ushort*)(bPtr3 + o + byteOff), v2_e8m0_scale(bPtr3[o + 16u]));
                    } else {
                        const uint k0 = r0 * 24u + blk;
                        w0 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + (k0 + 0u) * 10u), inBlk)]) * v2_e8m0_scale(slice[491520u + k0 + 0u]);
                        w1 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + (k0 + 24u) * 10u), inBlk)]) * v2_e8m0_scale(slice[491520u + k0 + 24u]);
                        w2 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + (k0 + 48u) * 10u), inBlk)]) * v2_e8m0_scale(slice[491520u + k0 + 48u]);
                        w3 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + (k0 + 72u) * 10u), inBlk)]) * v2_e8m0_scale(slice[491520u + k0 + 72u]);
                    }
                    const float4 x0 = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + c));
                    a0.x += dot(w0, x0); a1.x += dot(w1, x0); a2.x += dot(w2, x0); a3.x += dot(w3, x0);
                    if (bucket.count > 1u) {
                        const float4 x1 = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + c));
                        a0.y += dot(w0, x1); a1.y += dot(w1, x1); a2.y += dot(w2, x1); a3.y += dot(w3, x1);
                    }
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                if (laneId < 4u) {
                    const uint r = r0 + laneId;
                    float2 v2 = (laneId == 0u) ? a0 : ((laneId == 1u) ? a1 : ((laneId == 2u) ? a2 : a3));
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        if (outPtr[0] < 768u) {
                            const float oDel = float(as_type<half>(outPtr[1]));
                            v2.x += oDel * v2_bf16_to_f32(tg_z0[outPtr[0]]);
                            if (bucket.count > 1u) v2.y += oDel * v2_bf16_to_f32(tg_z1[outPtr[0]]);
                        }
                        v2 *= float(*(device const half*)(slice + 550912u + r * 2u));
                    }
                    intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(v2.x);
                    if (bucket.count > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(v2.y);
                }
            }
            return;
        }

        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        const uint bRow = tid >> 3u;
        const uint bGrp = tid & 7u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 24u) {
            const uint rem = min(24u, bucket.count - tBase);
            for (uint nPass = 0u; nPass < 2u; ++nPass) {
                const uint rowBase32 = tgid.x * 64u + nPass * 32u;
                if (rowBase32 >= 1024u) break;
                const uint sgN0 = simdId * 8u;
                const uint sgRowBase = rowBase32 + sgN0;

                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blk = 0u; blk < 24u; ++blk) {
                    const uint kOuter = blk * 32u;
                    if (tid < 96u) {
                        const uint aRow = tid >> 2u;
                        const uint aCol = (tid & 3u) << 3u;
                        if (aRow < rem) {
                            const uint pairIdx = compactedPairs[bucket.startOffset + tBase + aRow];
                            const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(pairIdx / 10u) * 768ul + ulong(kOuter + aCol));
                            *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                            *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                        } else {
                            *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                            *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
                        }
                    }
                    for (uint rHalf = 0u; rHalf < 32u; rHalf += 16u) {
                        const uint lr = rHalf + bRow;
                        const uint gr = rowBase32 + lr;
                        half4 w4 = half4(0.0h);
                        if (gr < 1024u) {
                            if (bucket.format == 1u) {
                                device const uchar* bPtr = slice + gr * 408u + blk * 17u;
                                const ushort pk = *(device const ushort*)(bPtr + (bGrp << 1u));
                                w4 = half4(v2_decode_mx4_fast(pk, v2_e8m0_scale(bPtr[16u])));
                            } else {
                                const uint kIdx = gr * 24u + blk;
                                w4 = half4(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + kIdx * 10u), bGrp)]) * v2_e8m0_scale(slice[491520u + kIdx]));
                            }
                        }
                        *(threadgroup half4*)(&tg_b_mma[lr][bGrp * 4u]) = w4;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> bTile, aTile;
                        simdgroup_load(bTile, &tg_b_mma[sgN0][kk], 36u, ulong2(0, 0), true);
                        simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                        if (rem > 8u) {
                            simdgroup_load(aTile, &tg_a[8u * 36u + kk], 36u);
                            simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                        }
                        if (rem > 16u) {
                            simdgroup_load(aTile, &tg_a[16u * 36u + kk], 36u);
                            simdgroup_multiply_accumulate(acc2, aTile, bTile, acc2);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
                simdgroup_matrix<float, 8, 8> tiles[3] = {acc0, acc1, acc2};
                for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
                    const uint tm0 = tIdx * 8u;
                    if (tm0 >= rem) break;
                    simdgroup_store(tiles[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + (e & 7u);
                        if (dm < rem && gR < 1024u) {
                            const uint pairIdx = compactedPairs[bucket.startOffset + tBase + dm];
                            float v = sgOut[e];
                            if (bucket.format == 2u) {
                                device const ushort* outPtr = (device const ushort*)(slice + 540672u + gR * 4u);
                                if (outPtr[0] < 768u) {
                                    v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(zLatentBF16[ulong(pairIdx / 10u) * 768ul + ulong(outPtr[0])]);
                                }
                                v *= float(*(device const half*)(slice + 550912u + gR * 2u));
                            }
                            intermOut[ulong(pairIdx) * 1024ul + ulong(gR)] = v2_moe_nemo_sqrelu(v);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2b: `v2_bimodal_moe_w2_per_pair` (`BN=32` `simdgroup_matrix` MMA + FP16-residual for `count >= 3`,
    //            Zero-L1-Miss `4`-row/SG FP32 SIMD-Dot for `count <= 2`!).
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
        if (bucket.count == 0u || bucket.format == 0u || bucket.format > 2u) return;
        if (bucket.format == 2u && p.layerCodebookIndex >= 29u) return;

        threadgroup half4 tg_cb[1024];    // 8,192 B
        threadgroup float tg_h2[2][1024]; // 8,192 B -> 16,384 B total (`2` TGs/core, `0` spill!)
        if (bucket.format == 2u) {
            device const half4* layerCB = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
            for (uint i = tid; i < 1024u; i += 128u) {
                tg_cb[i] = layerCB[i];
            }
        }

        device const uchar* slice = expertArena + bucket.arenaByteOffset;

        if (bucket.count <= 2u) {
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (bucket.count > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            device const float* h0 = intermIn + ulong(p0) * 1024ul;
            device const float* h1 = intermIn + ulong(p1) * 1024ul;
            for (uint i = tid * 4u; i < 1024u; i += 512u) {
                *(threadgroup float4*)(tg_h2[0] + i) = *(device const float4*)(h0 + i);
                if (bucket.count > 1u) *(threadgroup float4*)(tg_h2[1] + i) = *(device const float4*)(h1 + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint rowBase = tgid.x * 64u + simdId * 16u;
            if (rowBase >= 768u) return;
            const uint blkSub  = laneId >> 3u;
            const uint inBlk   = laneId & 7u;
            const uint byteOff = inBlk << 1u;
            const uint colSub  = laneId << 2u;

            for (uint rSub = 0u; rSub < 16u; rSub += 4u) {
                const uint r0 = rowBase + rSub;
                float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
                for (uint bBase = 0u; bBase < 32u; bBase += 4u) {
                    const uint blk = bBase + blkSub;
                    const uint c = (bBase << 5u) + colSub;
                    float4 w0, w1, w2, w3;
                    if (bucket.format == 1u) {
                        device const uchar* bPtr0 = slice + 417792u + r0 * 544u;
                        device const uchar* bPtr1 = bPtr0 + 544u, *bPtr2 = bPtr1 + 544u, *bPtr3 = bPtr2 + 544u;
                        const uint o = blk * 17u;
                        w0 = v2_decode_mx4_fast(*(device const ushort*)(bPtr0 + o + byteOff), v2_e8m0_scale(bPtr0[o + 16u]));
                        w1 = v2_decode_mx4_fast(*(device const ushort*)(bPtr1 + o + byteOff), v2_e8m0_scale(bPtr1[o + 16u]));
                        w2 = v2_decode_mx4_fast(*(device const ushort*)(bPtr2 + o + byteOff), v2_e8m0_scale(bPtr2[o + 16u]));
                        w3 = v2_decode_mx4_fast(*(device const ushort*)(bPtr3 + o + byteOff), v2_e8m0_scale(bPtr3[o + 16u]));
                    } else {
                        const uint k0 = r0 * 32u + blk;
                        w0 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + (k0 + 0u) * 10u), inBlk)]) * v2_e8m0_scale(slice[516096u + k0 + 0u]);
                        w1 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + (k0 + 32u) * 10u), inBlk)]) * v2_e8m0_scale(slice[516096u + k0 + 32u]);
                        w2 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + (k0 + 64u) * 10u), inBlk)]) * v2_e8m0_scale(slice[516096u + k0 + 64u]);
                        w3 = float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + (k0 + 96u) * 10u), inBlk)]) * v2_e8m0_scale(slice[516096u + k0 + 96u]);
                    }
                    const float4 h0v = *(threadgroup const float4*)(tg_h2[0] + c);
                    a0.x += dot(w0, h0v); a1.x += dot(w1, h0v); a2.x += dot(w2, h0v); a3.x += dot(w3, h0v);
                    if (bucket.count > 1u) {
                        const float4 h1v = *(threadgroup const float4*)(tg_h2[1] + c);
                        a0.y += dot(w0, h1v); a1.y += dot(w1, h1v); a2.y += dot(w2, h1v); a3.y += dot(w3, h1v);
                    }
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
                if (laneId < 4u) {
                    const uint r = r0 + laneId;
                    float2 v2 = (laneId == 0u) ? a0 : ((laneId == 1u) ? a1 : ((laneId == 2u) ? a2 : a3));
                    if (bucket.format == 2u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) {
                            const float d0 = float(as_type<half>(outPtr[1]));
                            v2.x += d0 * tg_h2[0][outPtr[0]];
                            if (bucket.count > 1u) v2.y += d0 * tg_h2[1][outPtr[0]];
                        }
                        if (outPtr[2] < 1024u) {
                            const float d1 = float(as_type<half>(outPtr[3]));
                            v2.x += d1 * tg_h2[0][outPtr[2]];
                            if (bucket.count > 1u) v2.y += d1 * tg_h2[1][outPtr[2]];
                        }
                        v2 *= float(*(device const half*)(slice + 552960u + r * 2u));
                    }
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = v2.x * effectiveWts[p0];
                    if (bucket.count > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = v2.y * effectiveWts[p1];
                }
            }
            return;
        }

        threadgroup half* tg_a_hi = (threadgroup half*)(&tg_h2[0][0]);
        threadgroup half* tg_a_lo = tg_a_hi + (24u * 36u);
        threadgroup half* tg_b_w2 = tg_a_lo + (24u * 36u);

        const uint bRow = tid >> 3u;
        const uint bGrp = tid & 7u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 24u) {
            const uint rem = min(24u, bucket.count - tBase);
            for (uint nPass = 0u; nPass < 2u; ++nPass) {
                const uint rowBase32 = tgid.x * 64u + nPass * 32u;
                if (rowBase32 >= 768u) break;
                const uint sgN0 = simdId * 8u;
                const uint sgRowBase = rowBase32 + sgN0;

                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> lo0  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blk = 0u; blk < 32u; ++blk) {
                    const uint kOuter = blk * 32u;
                    if (tid < 96u) {
                        const uint aRow = tid >> 2u;
                        const uint aCol = (tid & 3u) << 3u;
                        if (aRow < rem) {
                            const uint pairIdx = compactedPairs[bucket.startOffset + tBase + aRow];
                            device const float4* hPtr = (device const float4*)(intermIn + ulong(pairIdx) * 1024ul + ulong(kOuter + aCol));
                            const float4 f0 = hPtr[0];
                            const float4 f1 = hPtr[1];
                            const half4 hi0 = half4(f0);
                            const half4 hi1 = half4(f1);
                            *(threadgroup half4*)(&tg_a_hi[aRow * 36u + aCol + 0u]) = hi0;
                            *(threadgroup half4*)(&tg_a_hi[aRow * 36u + aCol + 4u]) = hi1;
                            if (aRow < 8u) {
                                *(threadgroup half4*)(&tg_a_lo[aRow * 36u + aCol + 0u]) = half4((f0 - float4(hi0)) * 2048.0f);
                                *(threadgroup half4*)(&tg_a_lo[aRow * 36u + aCol + 4u]) = half4((f1 - float4(hi1)) * 2048.0f);
                            }
                        } else {
                            *(threadgroup half4*)(&tg_a_hi[aRow * 36u + aCol + 0u]) = half4(0.0h);
                            *(threadgroup half4*)(&tg_a_hi[aRow * 36u + aCol + 4u]) = half4(0.0h);
                            if (aRow < 8u) {
                                *(threadgroup half4*)(&tg_a_lo[aRow * 36u + aCol + 0u]) = half4(0.0h);
                                *(threadgroup half4*)(&tg_a_lo[aRow * 36u + aCol + 4u]) = half4(0.0h);
                            }
                        }
                    }
                    for (uint rHalf = 0u; rHalf < 32u; rHalf += 16u) {
                        const uint lr = rHalf + bRow;
                        const uint gr = rowBase32 + lr;
                        half4 w4 = half4(0.0h);
                        if (gr < 768u) {
                            if (bucket.format == 1u) {
                                device const uchar* bPtr = slice + 417792u + gr * 544u + blk * 17u;
                                const ushort pk = *(device const ushort*)(bPtr + (bGrp << 1u));
                                w4 = half4(v2_decode_mx4_fast(pk, v2_e8m0_scale(bPtr[16u])));
                            } else {
                                const uint kIdx = gr * 32u + blk;
                                w4 = half4(float4(tg_cb[v2_extract_hobbit_10bit((device const ushort*)(slice + 245760u + kIdx * 10u), bGrp)]) * v2_e8m0_scale(slice[516096u + kIdx]));
                            }
                        }
                        *(threadgroup half4*)(&tg_b_w2[lr * 36u + bGrp * 4u]) = w4;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> bTile, aTile;
                        simdgroup_load(bTile, &tg_b_w2[sgN0 * 36u + kk], 36u, ulong2(0, 0), true);
                        simdgroup_load(aTile, &tg_a_hi[0u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                        if (rem <= 8u) {
                            simdgroup_load(aTile, &tg_a_lo[0u * 36u + kk], 36u);
                            simdgroup_multiply_accumulate(lo0, aTile, bTile, lo0);
                        }
                        if (rem > 8u) {
                            simdgroup_load(aTile, &tg_a_hi[8u * 36u + kk], 36u);
                            simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                        }
                        if (rem > 16u) {
                            simdgroup_load(aTile, &tg_a_hi[16u * 36u + kk], 36u);
                            simdgroup_multiply_accumulate(acc2, aTile, bTile, acc2);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                threadgroup float* sgOutHi = ((threadgroup float*)(&tg_h2[0][0])) + simdId * 128u;
                threadgroup float* sgOutLo = sgOutHi + 64u;
                simdgroup_matrix<float, 8, 8> tilesHi[3] = {acc0, acc1, acc2};
                for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
                    const uint tm0 = tIdx * 8u;
                    if (tm0 >= rem) break;
                    simdgroup_store(tilesHi[tIdx], sgOutHi, 8u);
                    if (tIdx == 0u && rem <= 8u) simdgroup_store(lo0, sgOutLo, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + (e & 7u);
                        if (dm < rem && gR < 768u) {
                            const uint pairIdx = compactedPairs[bucket.startOffset + tBase + dm];
                            float v = sgOutHi[e];
                            if (tIdx == 0u && rem <= 8u) v = fma(sgOutLo[e], (1.0f / 2048.0f), v);
                            if (bucket.format == 2u) {
                                device const ushort* outPtr = (device const ushort*)(slice + 544768u + gR * 8u);
                                if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * intermIn[ulong(pairIdx) * 1024ul + ulong(outPtr[0])];
                                if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * intermIn[ulong(pairIdx) * 1024ul + ulong(outPtr[2])];
                                v *= float(*(device const half*)(slice + 552960u + gR * 2u));
                            }
                            pairLatentOut[ulong(pairIdx) * 768ul + ulong(gR)] = v * effectiveWts[pairIdx];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2c: `v2_moe_combine_top10`
    // ------------------------------------------------------------------------
    // Fast `BN=16, BK=256/128` `100%`-LPDDR5-Cache-Line-Coalesced `count >= 3` MMA kernels (`16,384 B` SRAM = `2` TGs/core, `0` spill!):
    //   - `v2_bimodal_moe_w1_sqrelu_coalesced`: `8` adjacent lanes (`bBlk = tid & 7`) read `8` contiguous 32-col blocks
    //     (`136 B` MXFP4 / `80 B` HOBBIT) per row in ONE coalesced cache-line burst with ONLY `3` barrier pairs across `768` cols
    //     and ONLY `1` `simdgroup_matrix<float, 8, 8>` accumulator per warp!
    //   - `v2_bimodal_moe_w2_per_pair_coalesced`: `BN=16, BK=128` (`12,288 B <= 16,384 B` SRAM -> `2` TGs/core) with full
    //     `FP16 + FP16-Residual` intermediate precision across ALL rows (`1e-6` exact on `testMXFP4HeavyBucketPreservesFP32Intermediate`)
    //     and ONLY `8` barrier pairs across `1,024` cols (`4x` fewer barriers than `BK=32`)!
    kernel void v2_bimodal_moe_w1_sqrelu_coalesced(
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
        const V2ActiveExpertBucket bucket = activeBuckets[tgid.y];
        if (bucket.count == 0u || bucket.format == 0u || bucket.format > 2u) return;
        if (bucket.format == 2u && p.layerCodebookIndex >= 29u) return;

        threadgroup float4 tg_raw[1024]; // Exact 16,384 B -> 2 TGs/core (`8` warps/core), `0` spill!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;

        // Fast `count <= 4` Coalesced 8-Lane SIMD-Dot (`4` pairs in ONE pass, `12,288 B` SRAM = `2` TGs/core, `0` barriers in inner loop!):
        if (bucket.count <= 4u) {
            threadgroup ushort* tg_z0 = (threadgroup ushort*)tg_raw;
            threadgroup ushort* tg_z1 = tg_z0 + 768u;
            threadgroup ushort* tg_z2 = tg_z1 + 768u;
            threadgroup ushort* tg_z3 = tg_z2 + 768u;
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (bucket.count > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            const uint p2 = (bucket.count > 2u) ? compactedPairs[bucket.startOffset + 2u] : p0;
            const uint p3 = (bucket.count > 3u) ? compactedPairs[bucket.startOffset + 3u] : p0;
            device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
            device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
            device const ushort* z2 = zLatentBF16 + ulong(p2 / 10u) * 768ul;
            device const ushort* z3 = zLatentBF16 + ulong(p3 / 10u) * 768ul;
            for (uint i = tid * 4u; i < 768u; i += 512u) {
                *(threadgroup ulong*)(tg_z0 + i) = *(device const ulong*)(z0 + i);
                if (bucket.count > 1u) *(threadgroup ulong*)(tg_z1 + i) = *(device const ulong*)(z1 + i);
                if (bucket.count > 2u) *(threadgroup ulong*)(tg_z2 + i) = *(device const ulong*)(z2 + i);
                if (bucket.count > 3u) *(threadgroup ulong*)(tg_z3 + i) = *(device const ulong*)(z3 + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint rowBase = tgid.x * 64u + simdId * 16u;
            if (rowBase >= 1024u) return;
            const uint rowSub = laneId >> 3u;
            const uint inRow  = laneId & 7u;
            const uint blk0   = inRow * 3u;

            if (bucket.format == 1u) {
                for (uint rBase = 0u; rBase < 16u; rBase += 4u) {
                    const uint r = rowBase + rBase + rowSub;
                    float4 acc = float4(0.0f);
                    if (r < 1024u) {
                        device const uchar* rPtr = slice + ulong(r) * 408ul + ulong(blk0) * 17ul;
                        for (uint s = 0u; s < 3u; ++s) {
                            device const uchar* bp = rPtr + s * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            const uint c0 = (blk0 + s) * 32u;
                            for (uint g = 0u; g < 8u; g += 2u) {
                                const uint pk32 = v2_load_u32_unaligned(bp + (g << 1u));
                                const float4 wA = v2_decode_mx4_fast(ushort(pk32 & 0xFFFFu), sc);
                                const float4 wB = v2_decode_mx4_fast(ushort(pk32 >> 16u), sc);
                                const uint cSub = c0 + g * 4u;
                                const float4 x0A = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub));
                                const float4 x0B = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub + 4u));
                                acc.x += dot(wA, x0A) + dot(wB, x0B);
                                if (bucket.count > 1u) {
                                    const float4 x1A = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub));
                                    const float4 x1B = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub + 4u));
                                    acc.y += dot(wA, x1A) + dot(wB, x1B);
                                }
                                if (bucket.count > 2u) {
                                    const float4 x2A = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z2 + cSub));
                                    const float4 x2B = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z2 + cSub + 4u));
                                    acc.z += dot(wA, x2A) + dot(wB, x2B);
                                }
                                if (bucket.count > 3u) {
                                    const float4 x3A = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z3 + cSub));
                                    const float4 x3B = v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z3 + cSub + 4u));
                                    acc.w += dot(wA, x3A) + dot(wB, x3B);
                                }
                            }
                        }
                    }
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 1024u) {
                        intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                        if (bucket.count > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                        if (bucket.count > 2u) intermOut[ulong(p2) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.z);
                        if (bucket.count > 3u) intermOut[ulong(p3) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.w);
                    }
                }
            } else {
                for (uint rBase = 0u; rBase < 16u; rBase += 4u) {
                    const uint r = rowBase + rBase + rowSub;
                    float4 acc = float4(0.0f);
                    if (r < 1024u) {
                        const uint kBase = r * 24u + blk0;
                        for (uint s = 0u; s < 3u; ++s) {
                            const uint kIdx = kBase + s;
                            device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                            const uint u0 = uint(u[0]) | (uint(u[1]) << 16u);
                            const uint u1 = uint(u[2]) | (uint(u[3]) << 16u);
                            const uint u2 = uint(u[4]);
                            const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                            const uint c0 = (blk0 + s) * 32u;
                            const uint cIdx[8] = {
                                (u0 >>  0u) & 1023u, (u0 >> 10u) & 1023u, (u0 >> 20u) & 1023u, ((u0 >> 30u) | (u1 << 2u)) & 1023u,
                                (u1 >>  8u) & 1023u, (u1 >> 18u) & 1023u, ((u1 >> 28u) | (u2 << 4u)) & 1023u, (u2 >>  6u) & 1023u
                            };
                            for (uint g = 0u; g < 8u; ++g) {
                                const float4 w = float4(layerCBDev[cIdx[g]]) * sc;
                                const uint cSub = c0 + g * 4u;
                                acc.x += dot(w, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cSub)));
                                if (bucket.count > 1u) acc.y += dot(w, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cSub)));
                                if (bucket.count > 2u) acc.z += dot(w, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z2 + cSub)));
                                if (bucket.count > 3u) acc.w += dot(w, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z3 + cSub)));
                            }
                        }
                    }
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 1024u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        if (outPtr[0] < 768u) {
                            const uint oc = outPtr[0];
                            const float oDel = float(as_type<half>(outPtr[1]));
                            acc.x += oDel * v2_bf16_to_f32(tg_z0[oc]);
                            if (bucket.count > 1u) acc.y += oDel * v2_bf16_to_f32(tg_z1[oc]);
                            if (bucket.count > 2u) acc.z += oDel * v2_bf16_to_f32(tg_z2[oc]);
                            if (bucket.count > 3u) acc.w += oDel * v2_bf16_to_f32(tg_z3[oc]);
                        }
                        acc *= float(*(device const half*)(slice + 550912u + r * 2u));
                        intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                        if (bucket.count > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                        if (bucket.count > 2u) intermOut[ulong(p2) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.z);
                        if (bucket.count > 3u) intermOut[ulong(p3) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.w);
                    }
                }
            }
            return;
        }

        threadgroup half* tg_b16 = (threadgroup half*)tg_raw;           // [16][256] (8,192 B)
        threadgroup half* tg_a16 = ((threadgroup half*)tg_raw) + 4096u; // [16][256] (8,192 B)
        const uint bRow = tid >> 3u;
        const uint bBlk = tid & 7u;
        const uint sgN0 = (simdId & 1u) * 8u;
        const uint sgM0 = (simdId >> 1u) * 8u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
            const uint rem = min(16u, bucket.count - tBase);
            uint pairIdx[16], tokIdx[16];
            for (uint t = 0u; t < 16u; ++t) {
                const uint pr = (t < rem) ? compactedPairs[bucket.startOffset + tBase + t] : compactedPairs[bucket.startOffset + tBase];
                pairIdx[t] = pr;
                tokIdx[t] = pr / 10u;
            }
            const uint activeAItems = ((rem <= 8u) ? 8u : 16u) * 32u;

            for (uint nPass = 0u; nPass < 4u; ++nPass) {
                const uint rowBase16 = tgid.x * 64u + nPass * 16u;
                if (rowBase16 >= 1024u) break;
                const uint gRow = rowBase16 + bRow;
                const uint sgRowBase = rowBase16 + sgN0;
                simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blkBase = 0u; blkBase < 24u; blkBase += 8u) {
                    const uint blk = blkBase + bBlk;
                    const uint col0 = bBlk * 32u;
                    if (gRow < 1024u) {
                        if (bucket.format == 1u) {
                            device const uchar* bp = slice + gRow * 408u + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            for (uint g = 0u; g < 8u; ++g) {
                                const ushort pk = *(device const ushort*)(bp + (g << 1u));
                                *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + g * 4u]) = half4(v2_decode_mx4_fast(pk, sc));
                            }
                        } else {
                            const uint kIdx = gRow * 24u + blk;
                            device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                            const uint u0 = uint(u[0]) | (uint(u[1]) << 16u);
                            const uint u1 = uint(u[2]) | (uint(u[3]) << 16u);
                            const uint u2 = uint(u[4]);
                            const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 +  0u]) = half4(float4(layerCBDev[(u0 >>  0u) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 +  4u]) = half4(float4(layerCBDev[(u0 >> 10u) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 +  8u]) = half4(float4(layerCBDev[(u0 >> 20u) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + 12u]) = half4(float4(layerCBDev[((u0 >> 30u) | (u1 << 2u)) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + 16u]) = half4(float4(layerCBDev[(u1 >>  8u) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + 20u]) = half4(float4(layerCBDev[(u1 >> 18u) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + 24u]) = half4(float4(layerCBDev[((u1 >> 28u) | (u2 << 4u)) & 1023u]) * sc);
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + 28u]) = half4(float4(layerCBDev[(u2 >>  6u) & 1023u]) * sc);
                        }
                    } else {
                        for (uint g = 0u; g < 8u; ++g) {
                            *(threadgroup half4*)(&tg_b16[bRow * 256u + col0 + g * 4u]) = half4(0.0h);
                        }
                    }

                    for (uint idx = tid; idx < activeAItems; idx += 128u) {
                        const uint aRow = idx >> 5u;
                        const uint aCol = (idx & 31u) << 3u;
                        if (aRow < rem) {
                            const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(tokIdx[aRow]) * 768ul + ulong(blkBase * 32u + aCol));
                            *(threadgroup half4*)(&tg_a16[aRow * 256u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                            *(threadgroup half4*)(&tg_a16[aRow * 256u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                        } else {
                            *(threadgroup half4*)(&tg_a16[aRow * 256u + aCol + 0u]) = half4(0.0h);
                            *(threadgroup half4*)(&tg_a16[aRow * 256u + aCol + 4u]) = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgM0 < rem && sgRowBase < 1024u) {
                        for (uint kk = 0u; kk < 256u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> bTile, aTile;
                            simdgroup_load(bTile, &tg_b16[sgN0 * 256u + kk], 256u, ulong2(0, 0), true);
                            simdgroup_load(aTile, &tg_a16[sgM0 * 256u + kk], 256u);
                            simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgM0 < rem && sgRowBase < 1024u) {
                    threadgroup float* sgOut = ((threadgroup float*)tg_raw) + simdId * 64u;
                    simdgroup_store(acc, sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = sgM0 + (e >> 3u);
                        const uint gR = sgRowBase + (e & 7u);
                        if (dm < rem && gR < 1024u) {
                            float v = sgOut[e];
                            if (bucket.format == 2u) {
                                device const ushort* outPtr = (device const ushort*)(slice + 540672u + gR * 4u);
                                if (outPtr[0] < 768u) {
                                    v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(zLatentBF16[ulong(tokIdx[dm]) * 768ul + ulong(outPtr[0])]);
                                }
                                v *= float(*(device const half*)(slice + 550912u + gR * 2u));
                            }
                            intermOut[ulong(pairIdx[dm]) * 1024ul + ulong(gR)] = v2_moe_nemo_sqrelu(v);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    kernel void v2_bimodal_moe_w2_per_pair_coalesced(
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
        const V2ActiveExpertBucket bucket = activeBuckets[tgid.y];
        if (bucket.count == 0u || bucket.format == 0u || bucket.format > 2u) return;
        if (bucket.format == 2u && p.layerCodebookIndex >= 29u) return;

        threadgroup float4 tg_raw[1024]; // Exact 16,384 B -> 2 TGs/core (`8` warps/core), `0` spill!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;

        // Fast `count <= 4` Coalesced 8-Lane FP32 SIMD-Dot (`4` pairs in ONE pass, `16,384 B` SRAM = `4 x 1,024` FP32 activations, `2` TGs/core, `100%` FP32 intermediate exactness!):
        if (bucket.count <= 4u) {
            threadgroup float* tg_h0 = (threadgroup float*)tg_raw;
            threadgroup float* tg_h1 = tg_h0 + 1024u;
            threadgroup float* tg_h2 = tg_h1 + 1024u;
            threadgroup float* tg_h3 = tg_h2 + 1024u;
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (bucket.count > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            const uint p2 = (bucket.count > 2u) ? compactedPairs[bucket.startOffset + 2u] : p0;
            const uint p3 = (bucket.count > 3u) ? compactedPairs[bucket.startOffset + 3u] : p0;
            device const float* h0 = intermIn + ulong(p0) * 1024ul;
            device const float* h1 = intermIn + ulong(p1) * 1024ul;
            device const float* h2 = intermIn + ulong(p2) * 1024ul;
            device const float* h3 = intermIn + ulong(p3) * 1024ul;
            for (uint i = tid * 4u; i < 1024u; i += 512u) {
                *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(h0 + i);
                if (bucket.count > 1u) *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(h1 + i);
                if (bucket.count > 2u) *(threadgroup float4*)(tg_h2 + i) = *(device const float4*)(h2 + i);
                if (bucket.count > 3u) *(threadgroup float4*)(tg_h3 + i) = *(device const float4*)(h3 + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint rowBase = tgid.x * 64u + simdId * 16u;
            if (rowBase >= 768u) return;
            const uint rowSub = laneId >> 3u;
            const uint inRow  = laneId & 7u;
            const uint blk0   = inRow * 4u;

            if (bucket.format == 1u) {
                for (uint rBase = 0u; rBase < 16u; rBase += 4u) {
                    const uint r = rowBase + rBase + rowSub;
                    float4 acc = float4(0.0f);
                    if (r < 768u) {
                        device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul + ulong(blk0) * 17ul;
                        for (uint s = 0u; s < 4u; ++s) {
                            device const uchar* bp = rPtr + s * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            const uint c0 = (blk0 + s) * 32u;
                            for (uint g = 0u; g < 8u; g += 2u) {
                                const uint pk32 = v2_load_u32_unaligned(bp + (g << 1u));
                                const float4 wA = v2_decode_mx4_fast(ushort(pk32 & 0xFFFFu), sc);
                                const float4 wB = v2_decode_mx4_fast(ushort(pk32 >> 16u), sc);
                                const uint cSub = c0 + g * 4u;
                                acc.x += dot(wA, *(threadgroup const float4*)(tg_h0 + cSub)) + dot(wB, *(threadgroup const float4*)(tg_h0 + cSub + 4u));
                                if (bucket.count > 1u) acc.y += dot(wA, *(threadgroup const float4*)(tg_h1 + cSub)) + dot(wB, *(threadgroup const float4*)(tg_h1 + cSub + 4u));
                                if (bucket.count > 2u) acc.z += dot(wA, *(threadgroup const float4*)(tg_h2 + cSub)) + dot(wB, *(threadgroup const float4*)(tg_h2 + cSub + 4u));
                                if (bucket.count > 3u) acc.w += dot(wA, *(threadgroup const float4*)(tg_h3 + cSub)) + dot(wB, *(threadgroup const float4*)(tg_h3 + cSub + 4u));
                            }
                        }
                    }
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 768u) {
                        pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                        if (bucket.count > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                        if (bucket.count > 2u) pairLatentOut[ulong(p2) * 768ul + ulong(r)] = acc.z * effectiveWts[p2];
                        if (bucket.count > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = acc.w * effectiveWts[p3];
                    }
                }
            } else {
                for (uint rBase = 0u; rBase < 16u; rBase += 4u) {
                    const uint r = rowBase + rBase + rowSub;
                    float4 acc = float4(0.0f);
                    if (r < 768u) {
                        const uint kBase = r * 32u + blk0;
                        for (uint s = 0u; s < 4u; ++s) {
                            const uint kIdx = kBase + s;
                            device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                            const uint u0 = uint(u[0]) | (uint(u[1]) << 16u);
                            const uint u1 = uint(u[2]) | (uint(u[3]) << 16u);
                            const uint u2 = uint(u[4]);
                            const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                            const uint c0 = (blk0 + s) * 32u;
                            const uint cIdx[8] = {
                                (u0 >>  0u) & 1023u, (u0 >> 10u) & 1023u, (u0 >> 20u) & 1023u, ((u0 >> 30u) | (u1 << 2u)) & 1023u,
                                (u1 >>  8u) & 1023u, (u1 >> 18u) & 1023u, ((u1 >> 28u) | (u2 << 4u)) & 1023u, (u2 >>  6u) & 1023u
                            };
                            for (uint g = 0u; g < 8u; ++g) {
                                const float4 w = float4(layerCBDev[cIdx[g]]) * sc;
                                const uint cSub = c0 + g * 4u;
                                acc.x += dot(w, *(threadgroup const float4*)(tg_h0 + cSub));
                                if (bucket.count > 1u) acc.y += dot(w, *(threadgroup const float4*)(tg_h1 + cSub));
                                if (bucket.count > 2u) acc.z += dot(w, *(threadgroup const float4*)(tg_h2 + cSub));
                                if (bucket.count > 3u) acc.w += dot(w, *(threadgroup const float4*)(tg_h3 + cSub));
                            }
                        }
                    }
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 768u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) {
                            const uint oc0 = outPtr[0];
                            const float d0 = float(as_type<half>(outPtr[1]));
                            acc.x += d0 * tg_h0[oc0];
                            if (bucket.count > 1u) acc.y += d0 * tg_h1[oc0];
                            if (bucket.count > 2u) acc.z += d0 * tg_h2[oc0];
                            if (bucket.count > 3u) acc.w += d0 * tg_h3[oc0];
                        }
                        if (outPtr[2] < 1024u) {
                            const uint oc1 = outPtr[2];
                            const float d1 = float(as_type<half>(outPtr[3]));
                            acc.x += d1 * tg_h0[oc1];
                            if (bucket.count > 1u) acc.y += d1 * tg_h1[oc1];
                            if (bucket.count > 2u) acc.z += d1 * tg_h2[oc1];
                            if (bucket.count > 3u) acc.w += d1 * tg_h3[oc1];
                        }
                        acc *= float(*(device const half*)(slice + 552960u + r * 2u));
                        pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                        if (bucket.count > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                        if (bucket.count > 2u) pairLatentOut[ulong(p2) * 768ul + ulong(r)] = acc.z * effectiveWts[p2];
                        if (bucket.count > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = acc.w * effectiveWts[p3];
                    }
                }
            }
            return;
        }

        threadgroup half* tg_b16  = (threadgroup half*)tg_raw;           // [16][128] (0..<4,096 B)
        threadgroup half* tg_a_hi = ((threadgroup half*)tg_raw) + 2048u; // [16][128] (4,096..<8,192 B)
        threadgroup half* tg_a_lo = ((threadgroup half*)tg_raw) + 4096u; // [16][128] (8,192..<12,288 B)

        const uint bRow  = tid >> 3u;
        const uint bBlk4 = (tid & 7u) >> 1u;
        const uint bHalf = tid & 1u;
        const uint sgN0  = (simdId & 1u) * 8u;
        const uint sgM0  = (simdId >> 1u) * 8u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
            const uint rem = min(16u, bucket.count - tBase);
            uint pairIdx[16];
            for (uint t = 0u; t < 16u; ++t) {
                pairIdx[t] = (t < rem) ? compactedPairs[bucket.startOffset + tBase + t] : compactedPairs[bucket.startOffset + tBase];
            }
            const uint activeAItems = ((rem <= 8u) ? 8u : 16u) * 16u;

            for (uint nPass = 0u; nPass < 4u; ++nPass) {
                const uint rowBase16 = tgid.x * 64u + nPass * 16u;
                if (rowBase16 >= 768u) break;
                const uint gRow = rowBase16 + bRow;
                const uint sgRowBase = rowBase16 + sgN0;

                simdgroup_matrix<float, 8, 8> accHi = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> accLo = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blkBase = 0u; blkBase < 32u; blkBase += 4u) {
                    const uint blk = blkBase + bBlk4;
                    const uint col0 = bBlk4 * 32u + bHalf * 16u;
                    if (gRow < 768u) {
                        if (bucket.format == 1u) {
                            device const uchar* bp = slice + 417792u + gRow * 544u + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            const uint gStart = bHalf * 4u;
                            for (uint g = 0u; g < 4u; ++g) {
                                const ushort pk = *(device const ushort*)(bp + ((gStart + g) << 1u));
                                *(threadgroup half4*)(&tg_b16[bRow * 128u + col0 + g * 4u]) = half4(v2_decode_mx4_fast(pk, sc));
                            }
                        } else {
                            const uint kIdx = gRow * 32u + blk;
                            device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                            const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                            const uint gStart = bHalf * 4u;
                            for (uint g = 0u; g < 4u; ++g) {
                                const uint cIdx = v2_extract_hobbit_10bit(u, gStart + g);
                                *(threadgroup half4*)(&tg_b16[bRow * 128u + col0 + g * 4u]) = half4(float4(layerCBDev[cIdx]) * sc);
                            }
                        }
                    } else {
                        for (uint g = 0u; g < 4u; ++g) {
                            *(threadgroup half4*)(&tg_b16[bRow * 128u + col0 + g * 4u]) = half4(0.0h);
                        }
                    }

                    for (uint idx = tid; idx < activeAItems; idx += 128u) {
                        const uint aRow = idx >> 4u;
                        const uint aCol = (idx & 15u) << 3u;
                        if (aRow < rem) {
                            device const float4* hPtr = (device const float4*)(intermIn + ulong(pairIdx[aRow]) * 1024ul + ulong(blkBase * 32u + aCol));
                            const float4 f0 = hPtr[0];
                            const float4 f1 = hPtr[1];
                            const half4 hi0 = half4(f0);
                            const half4 hi1 = half4(f1);
                            *(threadgroup half4*)(&tg_a_hi[aRow * 128u + aCol + 0u]) = hi0;
                            *(threadgroup half4*)(&tg_a_hi[aRow * 128u + aCol + 4u]) = hi1;
                            *(threadgroup half4*)(&tg_a_lo[aRow * 128u + aCol + 0u]) = half4((f0 - float4(hi0)) * 2048.0f);
                            *(threadgroup half4*)(&tg_a_lo[aRow * 128u + aCol + 4u]) = half4((f1 - float4(hi1)) * 2048.0f);
                        } else {
                            *(threadgroup half4*)(&tg_a_hi[aRow * 128u + aCol + 0u]) = half4(0.0h);
                            *(threadgroup half4*)(&tg_a_hi[aRow * 128u + aCol + 4u]) = half4(0.0h);
                            *(threadgroup half4*)(&tg_a_lo[aRow * 128u + aCol + 0u]) = half4(0.0h);
                            *(threadgroup half4*)(&tg_a_lo[aRow * 128u + aCol + 4u]) = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgM0 < rem && sgRowBase < 768u) {
                        for (uint kk = 0u; kk < 128u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> bTile, aHi, aLo;
                            simdgroup_load(bTile, &tg_b16[sgN0 * 128u + kk], 128u, ulong2(0, 0), true);
                            simdgroup_load(aHi, &tg_a_hi[sgM0 * 128u + kk], 128u);
                            simdgroup_multiply_accumulate(accHi, aHi, bTile, accHi);
                            simdgroup_load(aLo, &tg_a_lo[sgM0 * 128u + kk], 128u);
                            simdgroup_multiply_accumulate(accLo, aLo, bTile, accLo);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgM0 < rem && sgRowBase < 768u) {
                    threadgroup float* sgOutHi = ((threadgroup float*)tg_raw) + simdId * 128u;
                    threadgroup float* sgOutLo = sgOutHi + 64u;
                    simdgroup_store(accHi, sgOutHi, 8u);
                    simdgroup_store(accLo, sgOutLo, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = sgM0 + (e >> 3u);
                        const uint gR = sgRowBase + (e & 7u);
                        if (dm < rem && gR < 768u) {
                            const uint pr = pairIdx[dm];
                            float v = fma(sgOutLo[e], (1.0f / 2048.0f), sgOutHi[e]);
                            if (bucket.format == 2u) {
                                device const ushort* outPtr = (device const ushort*)(slice + 544768u + gR * 8u);
                                if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * intermIn[ulong(pr) * 1024ul + ulong(outPtr[0])];
                                if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * intermIn[ulong(pr) * 1024ul + ulong(outPtr[2])];
                                v *= float(*(device const half*)(slice + 552960u + gR * 2u));
                            }
                            pairLatentOut[ulong(pr) * 768ul + ulong(gR)] = v * effectiveWts[pr];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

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

        let useCoalesced = ProcessInfo.processInfo.environment["TTDD_V2_MOE_MMA"] != "bk32"
        self.radixBucket512PSO = try makePSO("v2_moe_radix_bucket_512")
        self.decodeHobbitReferenceTestPSO = try makePSO("v2_decode_hobbit2d32_reference_test")
        let w1BK32 = try makePSO("v2_bimodal_moe_w1_sqrelu")
        let w2BK32 = try makePSO("v2_bimodal_moe_w2_per_pair")
        let w1Coal = try makePSO("v2_bimodal_moe_w1_sqrelu_coalesced")
        let w2Coal = try makePSO("v2_bimodal_moe_w2_per_pair_coalesced")
        self.w1SqReLUPSO = useCoalesced ? w1Coal : w1BK32
        self.w2PerPairPSO = useCoalesced ? w2Coal : w2BK32
        self.combineTop10PSO = try makePSO("v2_moe_combine_top10")
    }
}
