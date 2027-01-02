import Foundation
import Metal

/// Target `12 us` 512-Expert Parallel Radix-Bucket + Bimodal 2-Matrix `tanh`-Clamped Squared-ReLU Latent-MoE Metal 3.1 Kernels (`V2-M2.2`).
///
/// Supports mixed `816 KiB` `MXFP4` (`format == 1`, `2.0 KiB` `float2[256]` Direct-LUT SRAM, `8/8` TGs/core!) and
/// `544 KiB` `HOBBIT-2D32` Variant-D (`format == 2`, `8.0 KiB` `half4[1024]` SRAM codebook, `4/8` TGs/core, `0` inner-loop barriers!)
/// inside the same `expertArenaBuffer`, plus off-spine cold expert skip (`format == 0`) with `3.16f` weight renormalization
/// and `100%` deterministic `[M, 10, 768] -> [M, 768]` ordered top-10 combination (`0` racey atomic float adds!).
/// Variant parameters needed by the generated HOBBIT-2D32 Metal source.
public struct HobbitShaderVariant: Sendable {
    public let centroidCount: Int
    public let indexBits: Int
    public let packedBlockBytes: Int
    public let w2IndicesOffset: Int
    public let w1ScalesOffset: Int
    public let w2ScalesOffset: Int
    public let w1OutliersOffset: Int
    public let w2OutliersOffset: Int
    public let w1GainsOffset: Int
    public let w2GainsOffset: Int
    public init(
        centroidCount: Int, indexBits: Int, packedBlockBytes: Int,
        w2IndicesOffset: Int, w1ScalesOffset: Int, w2ScalesOffset: Int,
        w1OutliersOffset: Int, w2OutliersOffset: Int, w1GainsOffset: Int, w2GainsOffset: Int
    ) {
        self.centroidCount = centroidCount; self.indexBits = indexBits; self.packedBlockBytes = packedBlockBytes
        self.w2IndicesOffset = w2IndicesOffset; self.w1ScalesOffset = w1ScalesOffset; self.w2ScalesOffset = w2ScalesOffset
        self.w1OutliersOffset = w1OutliersOffset; self.w2OutliersOffset = w2OutliersOffset
        self.w1GainsOffset = w1GainsOffset; self.w2GainsOffset = w2GainsOffset
    }
}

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
        public var rowsPerTG: UInt32          // 64 default (`16` TGs W1 / `12` TGs W2); 32 when `batchM == 1` (`32` TGs W1 / `24` TGs W2)
        public var flags: UInt32 = 0          // bit 0: restore legacy double init barrier (`TTDD_V3_MXFP4_SINGLE_INIT_BARRIER=0`)

        public init(batchM: Int, layerCodebookIndex: Int, rowsPerTG: Int? = nil, flags: UInt32 = 0) {
            precondition(batchM >= 1 && batchM <= 32, "V2 MoE batchM must be in 1...32")
            precondition(layerCodebookIndex >= 0 && layerCodebookIndex < 29, "V2 codebook index must be in 0..<29")
            self.batchM = UInt32(batchM)
            self.layerCodebookIndex = UInt32(layerCodebookIndex)
            let effRows = rowsPerTG ?? 64
            self.rowsPerTG = UInt32(effRows)
            self.flags = flags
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
        uint rowsPerTG;          // 32 (`batchM == 1`) or 64 (`batchM >= 2`)
        uint flags;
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
        if (bucket.format == 2u && (p.layerCodebookIndex >= 29u || bucket.count <= 2u)) return;

        threadgroup float4 tg_raw[1024]; // Exact 16,384 B -> 2 TGs/core (`8` warps/core), `0` spill!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        // Exact-MXFP4 M>4 parity path: process assignments in pairs using the same FP32
        // per-row arithmetic order as the M<=2 path (K0 M=1), avoiding half-MMA rounding drift
        // between K0 M=1 and Tree-MTP target verification M=6.
        if (bucket.format == 1u && p.batchM > 4u) {
            threadgroup half2*  tg_mxLut = (threadgroup half2*)tg_raw;
            threadgroup ushort* tg_z0    = ((threadgroup ushort*)tg_raw) + 4096u;
            threadgroup ushort* tg_z1    = tg_z0 + 768u;
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rowBase = tgid.x * 64u + simdId * 16u;
            if (rowBase >= 1024u) return;
            const uint rowSub = laneId >> 4u;
            const uint inRow  = laneId & 15u;
            const uint blkSub = inRow >> 1u;
            const uint half16 = inRow & 1u;
            for (uint pairBase = 0u; pairBase < bucket.count; pairBase += 2u) {
                const uint cnt = min(2u, bucket.count - pairBase);
                const uint p0 = compactedPairs[bucket.startOffset + pairBase];
                const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + pairBase + 1u] : p0;
                device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
                device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
                for (uint i = tid * 4u; i < 768u; i += 512u) {
                    *(threadgroup ulong*)(tg_z0 + i) = *(device const ulong*)(z0 + i);
                    if (cnt > 1u) *(threadgroup ulong*)(tg_z1 + i) = *(device const ulong*)(z1 + i);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float2 acc = float2(0.0f);
                    if (r < 1024u) {
                        device const uchar* rPtr = slice + ulong(r) * 408ul;
                        for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            device const uchar* bp = rPtr + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            device const uchar* nb = bp + half16 * 8u;
                            const uint cSub = blk * 32u + half16 * 16u;
                            float2 raw = float2(0.0f);
                            for (uint b = 0u; b < 8u; b += 2u) {
                                const float4 u4 = float4(float2(tg_mxLut[nb[b]]), float2(tg_mxLut[nb[b + 1u]]));
                                const uint cCol = cSub + b * 2u;
                                raw.x += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cCol)));
                                if (cnt > 1u) raw.y += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cCol)));
                            }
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
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }


        // Zero-Spill M2 G14G `count <= 2` (`<= 28` VGPRs, `1` `float2` accumulator + `1.0 KiB` SRAM Byte-LUT for MXFP4 / `8.0 KiB` SRAM Codebook for HOBBIT!):
        //   - Notice at `M = 1`, `100%` of buckets have `count == 1` (`<= 2`), and at `M = 6` / `M = 20`, `70%+` of buckets have `count <= 2`!
        //   - `tg_mxLut[256]` (`1,024 B` SRAM) decodes `2` E2M1 nibbles in ONE SRAM load (`0` ALU shifts/branches!), lifting `MXFP4` from `19 GB/s -> 46+ GB/s`!
        if (bucket.count <= 2u) {
            threadgroup half4*  tg_cb    = (threadgroup half4*)tg_raw;            // 8,192 B (HOBBIT)
            threadgroup half2*  tg_mxLut = (threadgroup half2*)tg_raw;            // 1,024 B (MXFP4 byte LUT!)
            threadgroup ushort* tg_z0    = ((threadgroup ushort*)tg_raw) + 4096u; // 1,536 B
            threadgroup ushort* tg_z1    = tg_z0 + 768u;                          // 1,536 B
            if (bucket.format == 1u) {
                for (uint i = tid; i < 256u; i += 128u) {
                    tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (uint i = tid; i < 1024u; i += 128u) { tg_cb[i] = layerCBDev[i]; }
            }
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
            const uint rowSub = laneId >> 4u; // 0..1 (`2` rows/warp!)
            const uint inRow  = laneId & 15u; // 0..15 (`16` lanes/row!)
            const uint blkSub = inRow >> 1u;  // 0..7 (`8` contiguous blocks!)
            const uint half16 = inRow & 1u;   // 0..1 (`16` cols/lane!)

            if (bucket.format == 1u) {
                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float2 acc = float2(0.0f);
                    if (r < 1024u) {
                        device const uchar* rPtr = slice + ulong(r) * 408ul;
                        for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            device const uchar* bp = rPtr + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            device const uchar* nb = bp + half16 * 8u;
                            const uint cSub = blk * 32u + half16 * 16u;
                            float2 raw = float2(0.0f);
                            for (uint b = 0u; b < 8u; b += 2u) {
                                const float4 u4 = float4(float2(tg_mxLut[nb[b]]), float2(tg_mxLut[nb[b + 1u]]));
                                const uint cCol = cSub + b * 2u;
                                raw.x += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cCol)));
                                if (cnt > 1u) raw.y += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cCol)));
                            }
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
            } else {
                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float2 acc = float2(0.0f);
                    if (r < 1024u) {
                        for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            const uint kIdx = r * 24u + blk;
                            device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                            const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                            const uint g0 = half16 * 4u;
                            const uint cSub = blk * 32u + half16 * 16u;
                            float2 raw = float2(0.0f);
                            for (uint g = 0u; g < 4u; ++g) {
                                const float4 u4 = float4(tg_cb[v2_extract_hobbit_10bit(u, g0 + g)]);
                                const uint cCol = cSub + g * 4u;
                                raw.x += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cCol)));
                                if (cnt > 1u) raw.y += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cCol)));
                            }
                            acc = fma(raw, float2(sc), acc);
                        }
                    }
                    acc += simd_shuffle_xor(acc, 8u);
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 1024u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                        if (outPtr[0] < 768u) {
                            const uint oc = outPtr[0];
                            const float oDel = float(as_type<half>(outPtr[1]));
                            acc.x += oDel * v2_bf16_to_f32(tg_z0[oc]);
                            if (cnt > 1u) acc.y += oDel * v2_bf16_to_f32(tg_z1[oc]);
                        }
                        acc *= float(*(device const half*)(slice + 550912u + r * 2u));
                        intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                        if (cnt > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                    }
                }
            }
            return;
        }

        // Zero-Spill M2 G14G `count >= 3`:
        //   - `MXFP4` (`format == 1`) uses `BN = 64, BK = 32` (`tg_mxLut[256]` `1,024 B` + `tg_b[64][36]` `4,608 B` + `tg_a[16][36]` `1,152 B` = `6,880 B` SRAM -> `4` TGs/core, `1` `nPass` over all `64` rows!)
        //   - `HOBBIT` (`format == 2`) uses `BN = 32, BK = 64` (`tg_cb[1024]` `8,192 B` + `tg_b[32][68]` `4,352 B` + `tg_a[16][68]` `2,176 B` = `14,720 B` SRAM -> `2` TGs/core!)
        if (bucket.format == 1u) {
            threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;            // 0..<1,024 B
            threadgroup half*  tg_b64   = ((threadgroup half*)tg_raw) + 512u;    // [64][36] (1,024..<5,632 B)
            threadgroup half*  tg_a16m  = tg_b64 + (64u * 36u);                  // [16][36] (5,632..<6,784 B)
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rowBase64 = tgid.x * 64u;
            if (rowBase64 >= 1024u) return;
            const uint bRow64 = tid >> 1u;        // 0..63
            const uint bHalf  = tid & 1u;         // 0..1 (`16` cols/thread)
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
                        device const uchar* bp = slice + gRow64 * 408u + blk * 17u;
                        const half sc = half(v2_e8m0_scale(bp[16u]));
                        device const uchar* nb = bp + bHalf * 8u;
                        for (uint b = 0u; b < 8u; b += 2u) {
                            const half4 w4 = half4(tg_mxLut[nb[b]], tg_mxLut[nb[b + 1u]]) * sc;
                            *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + b * 2u]) = w4;
                        }
                    } else {
                        for (uint b = 0u; b < 8u; b += 2u) {
                            *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + b * 2u]) = half4(0.0h);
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
            return;
        }

        // Zero-Spill M2 G14G `count >= 5` `BN=32, BK=64` MMA (`tg_cb` `8,192 B` + `tg_b[32][68]` `4,352 B` + `tg_a[16][68]` `2,176 B` = `14,720 B <= 16,384 B` SRAM!):
        threadgroup half4* tg_cb32 = (threadgroup half4*)tg_raw;                  // 0..<8,192 B
        threadgroup half*  tg_b32  = ((threadgroup half*)tg_raw) + 4096u;         // [32][68] (8,192..<12,544 B)
        threadgroup half*  tg_a16  = tg_b32 + (32u * 68u);                        // [16][68] (12,544..<14,720 B)
        if (bucket.format == 2u) {
            for (uint i = tid; i < 1024u; i += 128u) {
                tg_cb32[i] = layerCBDev[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bRow  = tid >> 2u;            // 0..31
        const uint bBlk2 = (tid & 3u) >> 1u;     // 0 or 1 (`2` blocks = `64` cols/step)
        const uint bHalf = tid & 1u;             // 0 or 1 (`16` cols/thread)
        const uint sgN0  = simdId * 8u;          // 0, 8, 16, 24
        const uint rowsPerTG32 = (p.rowsPerTG == 32u) ? 32u : 64u;
        const uint nPasses32   = (rowsPerTG32 == 32u) ? 1u : 2u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
            const uint rem = min(16u, bucket.count - tBase);
            for (uint nPass = 0u; nPass < nPasses32; ++nPass) {
                const uint rowBase32 = tgid.x * rowsPerTG32 + nPass * 32u;
                if (rowBase32 >= 1024u) break;
                const uint rowLim = min(1024u, rowBase32 + rowsPerTG32);
                const uint gRow = rowBase32 + bRow;
                const uint sgRowBase = rowBase32 + sgN0;
                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blkBase = 0u; blkBase < 24u; blkBase += 2u) {
                    const uint blk = blkBase + bBlk2;
                    const uint col0 = bBlk2 * 32u + bHalf * 16u;
                    const uint gStart = bHalf * 4u;
                    if (gRow < rowLim) {
                        if (bucket.format == 1u) {
                            device const uchar* bp = slice + gRow * 408u + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            for (uint g = 0u; g < 4u; ++g) {
                                const ushort pk = *(device const ushort*)(bp + ((gStart + g) << 1u));
                                *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(v2_decode_mx4_fast(pk, sc));
                            }
                        } else {
                            const uint kIdx = gRow * 24u + blk;
                            device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                            const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                            for (uint g = 0u; g < 4u; ++g) {
                                const uint cIdx = v2_extract_hobbit_10bit(u, gStart + g);
                                *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(float4(tg_cb32[cIdx]) * sc);
                            }
                        }
                    } else {
                        for (uint g = 0u; g < 4u; ++g) {
                            *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(0.0h);
                        }
                    }

                    const uint aRow = tid >> 3u;
                    const uint aCol = (tid & 7u) << 3u;
                    if (aRow < rem) {
                        const uint tok = compactedPairs[bucket.startOffset + tBase + aRow] / 10u;
                        const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(tok) * 768ul + ulong(blkBase * 32u + aCol));
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                    } else {
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(0.0h);
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgRowBase < rowLim) {
                        for (uint kk = 0u; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> bTile, aTile;
                            simdgroup_load(bTile, &tg_b32[sgN0 * 68u + kk], 68u, ulong2(0, 0), true);
                            simdgroup_load(aTile, &tg_a16[0u * 68u + kk], 68u);
                            simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                            if (rem > 8u) {
                                simdgroup_load(aTile, &tg_a16[8u * 68u + kk], 68u);
                                simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgRowBase < rowLim) {
                    threadgroup float* sgOut = ((threadgroup float*)tg_a16) + simdId * 64u;
                    simdgroup_matrix<float, 8, 8> tiles[2] = {acc0, acc1};
                    for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                        const uint tm0 = tIdx * 8u;
                        if (tm0 >= rem) break;
                        simdgroup_store(tiles[tIdx], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint e = laneId; e < 64u; e += 32u) {
                            const uint dm = tm0 + (e >> 3u);
                            const uint gR = sgRowBase + (e & 7u);
                            if (dm < rem && gR < rowLim) {
                                const uint pr = compactedPairs[bucket.startOffset + tBase + dm];
                                float v = sgOut[e];
                                if (bucket.format == 2u) {
                                    device const ushort* outPtr = (device const ushort*)(slice + 540672u + gR * 4u);
                                    if (outPtr[0] < 768u) {
                                        v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(zLatentBF16[ulong(pr / 10u) * 768ul + ulong(outPtr[0])]);
                                    }
                                    v *= float(*(device const half*)(slice + 550912u + gR * 2u));
                                }
                                intermOut[ulong(pr) * 1024ul + ulong(gR)] = v2_moe_nemo_sqrelu(v);
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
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
        if (bucket.format == 2u && (p.layerCodebookIndex >= 29u || bucket.count <= 2u)) return;

        threadgroup float4 tg_raw[1024]; // Exact 16,384 B -> 2 TGs/core (`8` warps/core), `0` spill!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        // Exact-MXFP4 M>4 parity path: pair-loop FP32 intermediate/accumulation matching
        // the M<=2 arithmetic order used by K0 M=1.
        if (bucket.format == 1u && p.batchM > 4u) {
            threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;
            threadgroup float* tg_h0    = ((threadgroup float*)tg_raw) + 256u;
            threadgroup float* tg_h1    = tg_h0 + 1024u;
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rowBase = tgid.x * 64u + simdId * 16u;
            if (rowBase >= 768u) return;
            const uint rowSub = laneId >> 4u;
            const uint inRow  = laneId & 15u;
            const uint blkSub = inRow >> 1u;
            const uint half16 = inRow & 1u;
            for (uint pairBase = 0u; pairBase < bucket.count; pairBase += 2u) {
                const uint cnt = min(2u, bucket.count - pairBase);
                const uint p0 = compactedPairs[bucket.startOffset + pairBase];
                const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + pairBase + 1u] : p0;
                for (uint i = tid * 4u; i < 1024u; i += 512u) {
                    *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                    if (cnt > 1u) *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float2 acc = float2(0.0f);
                    if (r < 768u) {
                        device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul;
                        for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            device const uchar* bp = rPtr + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            device const uchar* nb = bp + half16 * 8u;
                            const uint cSub = blk * 32u + half16 * 16u;
                            float2 raw = float2(0.0f);
                            for (uint b = 0u; b < 8u; b += 2u) {
                                const float4 u4 = float4(float2(tg_mxLut[nb[b]]), float2(tg_mxLut[nb[b + 1u]]));
                                const uint cCol = cSub + b * 2u;
                                raw.x += dot(u4, *(threadgroup const float4*)(tg_h0 + cCol));
                                if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h1 + cCol));
                            }
                            acc = fma(raw, float2(sc), acc);
                        }
                    }
                    acc += simd_shuffle_xor(acc, 8u);
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 768u) {
                        pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                        if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }


        // Zero-Spill M2 G14G `count <= 2` (`<= 28` VGPRs, `1` `float2` accumulator + `1.0 KiB` SRAM Byte-LUT for MXFP4 / `8.0 KiB` SRAM Codebook for HOBBIT!):
        //   - Plus `count == 3..4` `MXFP4` (`100%` exact FP32 intermediate for `testMXFP4HeavyBucketPreservesFP32Intermediate`!)
        if (bucket.count <= 2u || (bucket.format == 1u && bucket.count <= 4u)) {
            const uint cnt = bucket.count;
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            const uint p2 = (cnt > 2u) ? compactedPairs[bucket.startOffset + 2u] : p0;
            const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p0;
            const uint rowBase = tgid.x * 64u + simdId * 16u;
            const uint rowSub  = laneId >> 4u; // 0..1 (`2` rows/warp!)
            const uint inRow   = laneId & 15u; // 0..15 (`16` lanes/row!)
            const uint blkSub  = inRow >> 1u;  // 0..7 (`8` contiguous blocks!)
            const uint half16  = inRow & 1u;   // 0..1 (`16` cols/lane!)

            if (bucket.format == 1u && cnt <= 2u) {
                threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;            // 1,024 B
                threadgroup float* tg_h0    = ((threadgroup float*)tg_raw) + 256u;   // 4,096 B
                threadgroup float* tg_h1    = tg_h0 + 1024u;                         // 4,096 B
                for (uint i = tid; i < 256u; i += 128u) {
                    tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid * 4u; i < 1024u; i += 512u) {
                    *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                    if (cnt > 1u) *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rowBase >= 768u) return;

                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float2 acc = float2(0.0f);
                    if (r < 768u) {
                        device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul;
                        for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            device const uchar* bp = rPtr + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            device const uchar* nb = bp + half16 * 8u;
                            const uint cSub = blk * 32u + half16 * 16u;
                            float2 raw = float2(0.0f);
                            for (uint b = 0u; b < 8u; b += 2u) {
                                const float4 u4 = float4(float2(tg_mxLut[nb[b]]), float2(tg_mxLut[nb[b + 1u]]));
                                const uint cCol = cSub + b * 2u;
                                raw.x += dot(u4, *(threadgroup const float4*)(tg_h0 + cCol));
                                if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h1 + cCol));
                            }
                            acc = fma(raw, float2(sc), acc);
                        }
                    }
                    acc += simd_shuffle_xor(acc, 8u);
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 768u) {
                        pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                        if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                    }
                }
            } else if (bucket.format == 1u) {
                // `cnt == 3..4` `MXFP4`: `16,384 B` SRAM (`4 x 1,024` FP32 activations) for `100%` exact FP32 intermediate!
                threadgroup float* tg_h0 = (threadgroup float*)tg_raw;
                threadgroup float* tg_h1 = tg_h0 + 1024u;
                threadgroup float* tg_h2 = tg_h1 + 1024u;
                threadgroup float* tg_h3 = tg_h2 + 1024u;
                for (uint i = tid * 4u; i < 1024u; i += 512u) {
                    *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                    *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
                    *(threadgroup float4*)(tg_h2 + i) = *(device const float4*)(intermIn + ulong(p2) * 1024ul + ulong(i));
                    if (cnt > 3u) *(threadgroup float4*)(tg_h3 + i) = *(device const float4*)(intermIn + ulong(p3) * 1024ul + ulong(i));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rowBase >= 768u) return;

                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float4 acc = float4(0.0f);
                    if (r < 768u) {
                        device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul;
                        for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            device const uchar* bp = rPtr + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            const uint pk0 = v2_load_u32_unaligned(bp + half16 * 8u);
                            const uint pk1 = v2_load_u32_unaligned(bp + half16 * 8u + 4u);
                            const float4 u0 = v2_decode_mx4_fast(ushort(pk0 & 0xFFFFu), 1.0f);
                            const float4 u1 = v2_decode_mx4_fast(ushort(pk0 >> 16u), 1.0f);
                            const float4 u2 = v2_decode_mx4_fast(ushort(pk1 & 0xFFFFu), 1.0f);
                            const float4 u3 = v2_decode_mx4_fast(ushort(pk1 >> 16u), 1.0f);
                            const uint cSub = blk * 32u + half16 * 16u;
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
                            acc = fma(raw, float4(sc), acc);
                        }
                    }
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
            } else {
                // `cnt <= 2` `HOBBIT-2D32`: `tg_cb[1024]` (`8,192 B`) + `tg_h[2][1024]` (`8,192 B`) = `16,384 B` SRAM in ONE barrier!
                threadgroup half4* tg_cb = (threadgroup half4*)tg_raw;            // 8,192 B
                threadgroup float* tg_h0 = ((threadgroup float*)tg_raw) + 2048u;  // 4,096 B
                threadgroup float* tg_h1 = tg_h0 + 1024u;                         // 4,096 B
                for (uint i = tid; i < 1024u; i += 128u) { tg_cb[i] = layerCBDev[i]; }
                for (uint i = tid * 4u; i < 1024u; i += 512u) {
                    *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                    if (cnt > 1u) *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rowBase >= 768u) return;

                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float2 acc = float2(0.0f);
                    if (r < 768u) {
                        for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            const uint kIdx = r * 32u + blk;
                            device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                            const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                            const uint g0 = half16 * 4u;
                            const uint cSub = blk * 32u + half16 * 16u;
                            float2 raw = float2(0.0f);
                            for (uint g = 0u; g < 4u; ++g) {
                                const float4 u4 = float4(tg_cb[v2_extract_hobbit_10bit(u, g0 + g)]);
                                const uint cCol = cSub + g * 4u;
                                raw.x += dot(u4, *(threadgroup const float4*)(tg_h0 + cCol));
                                if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h1 + cCol));
                            }
                            acc = fma(raw, float2(sc), acc);
                        }
                    }
                    acc += simd_shuffle_xor(acc, 8u);
                    acc += simd_shuffle_xor(acc, 4u);
                    acc += simd_shuffle_xor(acc, 2u);
                    acc += simd_shuffle_xor(acc, 1u);
                    if (inRow == 0u && r < 768u) {
                        device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                        if (outPtr[0] < 1024u) {
                            const float d0 = float(as_type<half>(outPtr[1]));
                            acc.x += d0 * tg_h0[outPtr[0]];
                            if (cnt > 1u) acc.y += d0 * tg_h1[outPtr[0]];
                        }
                        if (outPtr[2] < 1024u) {
                            const float d1 = float(as_type<half>(outPtr[3]));
                            acc.x += d1 * tg_h0[outPtr[2]];
                            if (cnt > 1u) acc.y += d1 * tg_h1[outPtr[2]];
                        }
                        acc *= float(*(device const half*)(slice + 552960u + r * 2u));
                        pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                        if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                    }
                }
            }
            return;
        }

        // `count >= 5` `MXFP4` (`BN = 64, BK = 32`, `1` `nPass` over all `64` rows + `1.0 KiB` SRAM Byte-LUT -> `6,784 B` SRAM = `4` TGs/core!):
        if (bucket.format == 1u) {
            threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;            // 0..<1,024 B
            threadgroup half*  tg_b64   = ((threadgroup half*)tg_raw) + 512u;    // [64][36] (1,024..<5,632 B)
            threadgroup half*  tg_a16m  = tg_b64 + (64u * 36u);                  // [16][36] (5,632..<6,784 B)
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rowBase64 = tgid.x * 64u;
            if (rowBase64 >= 768u) return;
            const uint bRow64 = tid >> 1u;        // 0..63
            const uint bHalf  = tid & 1u;         // 0..1 (`16` cols/thread)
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
                        device const uchar* bp = slice + 417792u + gRow64 * 544u + blk * 17u;
                        const half sc = half(v2_e8m0_scale(bp[16u]));
                        device const uchar* nb = bp + bHalf * 8u;
                        for (uint b = 0u; b < 8u; b += 2u) {
                            const half4 w4 = half4(tg_mxLut[nb[b]], tg_mxLut[nb[b + 1u]]) * sc;
                            *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + b * 2u]) = w4;
                        }
                    } else {
                        for (uint b = 0u; b < 8u; b += 2u) {
                            *(threadgroup half4*)(&tg_b64[bRow64 * 36u + col0 + b * 2u]) = half4(0.0h);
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
            return;
        }

        // Zero-Spill M2 G14G `count >= 5` `BN=32, BK=64` Single-MMA:
        threadgroup half4* tg_cb32 = (threadgroup half4*)tg_raw;                  // 0..<8,192 B
        threadgroup half*  tg_b32  = ((threadgroup half*)tg_raw) + 4096u;         // [32][68] (8,192..<12,544 B)
        threadgroup half*  tg_a16  = tg_b32 + (32u * 68u);                        // [16][68] (12,544..<14,720 B)
        if (bucket.format == 2u) {
            for (uint i = tid; i < 1024u; i += 128u) {
                tg_cb32[i] = layerCBDev[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bRow  = tid >> 2u;            // 0..31
        const uint bBlk2 = (tid & 3u) >> 1u;     // 0 or 1 (`2` blocks = `64` cols/step)
        const uint bHalf = tid & 1u;             // 0 or 1 (`16` cols/thread)
        const uint sgN0  = simdId * 8u;          // 0, 8, 16, 24
        const uint rowsPerTGW2 = (p.rowsPerTG == 32u) ? 32u : 64u;
        const uint nPassesW2   = (rowsPerTGW2 == 32u) ? 1u : 2u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
            const uint rem = min(16u, bucket.count - tBase);
            for (uint nPass = 0u; nPass < nPassesW2; ++nPass) {
                const uint rowBase32 = tgid.x * rowsPerTGW2 + nPass * 32u;
                if (rowBase32 >= 768u) break;
                const uint rowLim = min(768u, rowBase32 + rowsPerTGW2);
                const uint gRow = rowBase32 + bRow;
                const uint sgRowBase = rowBase32 + sgN0;

                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blkBase = 0u; blkBase < 32u; blkBase += 2u) {
                    const uint blk = blkBase + bBlk2;
                    const uint col0 = bBlk2 * 32u + bHalf * 16u;
                    const uint gStart = bHalf * 4u;
                    if (gRow < rowLim) {
                        if (bucket.format == 1u) {
                            device const uchar* bp = slice + 417792u + gRow * 544u + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            for (uint g = 0u; g < 4u; ++g) {
                                const ushort pk = *(device const ushort*)(bp + ((gStart + g) << 1u));
                                *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(v2_decode_mx4_fast(pk, sc));
                            }
                        } else {
                            const uint kIdx = gRow * 32u + blk;
                            device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                            const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                            for (uint g = 0u; g < 4u; ++g) {
                                const uint cIdx = v2_extract_hobbit_10bit(u, gStart + g);
                                *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(float4(tg_cb32[cIdx]) * sc);
                            }
                        }
                    } else {
                        for (uint g = 0u; g < 4u; ++g) {
                            *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(0.0h);
                        }
                    }

                    const uint aRow = tid >> 3u;
                    const uint aCol = (tid & 7u) << 3u;
                    if (aRow < rem) {
                        const uint pr = compactedPairs[bucket.startOffset + tBase + aRow];
                        device const float4* hPtr = (device const float4*)(intermIn + ulong(pr) * 1024ul + ulong(blkBase * 32u + aCol));
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(hPtr[0]);
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(hPtr[1]);
                    } else {
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(0.0h);
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgRowBase < 768u) {
                        for (uint kk = 0u; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> bTile, aTile;
                            simdgroup_load(bTile, &tg_b32[sgN0 * 68u + kk], 68u, ulong2(0, 0), true);
                            simdgroup_load(aTile, &tg_a16[0u * 68u + kk], 68u);
                            simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                            if (rem > 8u) {
                                simdgroup_load(aTile, &tg_a16[8u * 68u + kk], 68u);
                                simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgRowBase < rowLim) {
                    threadgroup float* sgOut = ((threadgroup float*)tg_a16) + simdId * 64u;
                    simdgroup_matrix<float, 8, 8> tiles[2] = {acc0, acc1};
                    for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                        const uint tm0 = tIdx * 8u;
                        if (tm0 >= rem) break;
                        simdgroup_store(tiles[tIdx], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint e = laneId; e < 64u; e += 32u) {
                            const uint dm = tm0 + (e >> 3u);
                            const uint gR = sgRowBase + (e & 7u);
                            if (dm < rem && gR < rowLim) {
                                const uint pr = compactedPairs[bucket.startOffset + tBase + dm];
                                float v = sgOut[e];
                                if (bucket.format == 2u) {
                                    device const ushort* outPtr = (device const ushort*)(slice + 544768u + gR * 8u);
                                    if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * intermIn[ulong(pr) * 1024ul + ulong(outPtr[0])];
                                    if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * intermIn[ulong(pr) * 1024ul + ulong(outPtr[2])];
                                    v *= float(*(device const half*)(slice + 552960u + gR * 2u));
                                }
                                pairLatentOut[ulong(pr) * 768ul + ulong(gR)] = v * effectiveWts[pr];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Dedicated High-Occupancy `MXFP4` (`8,192 B` SRAM = `4` TGs/core = `2.0x` M2 warps!)
    // vs `HOBBIT-2D32` (`16,384 B` SRAM = `2` TGs/core) Split PSOs (`w1MXFP4OnlyPSO` + `w1HobbitOnlyPSO` / `w2MXFP4OnlyPSO` + `w2HobbitOnlyPSO`):
    //   - Splitting `MXFP4` (`70..85%` of all MoE bytes!) out of the `16,384 B` `tg_cb[1024]` SRAM declaration
    //     immediately doubles Apple M2 (`G14G`) threadgroup occupancy from `2` TGs/core (`8` warps) to `4` TGs/core (`16` warps),
    //     while early-returning `if (bucket.format != 1u) return;` TGs retire in `< 20 ns` with ZERO indirect-dispatch argument changes!
    // ------------------------------------------------------------------------
    kernel void v2_bimodal_moe_w1_mxfp4_fast(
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
        const bool singleBarrier = ((p.flags & 1u) == 0u);

        // Exact `6,784 B <= 8,192 B` SRAM -> `4` TGs/core (`16` warps/core on M2 G14G!), `0` spill!
        threadgroup float4 tg_raw[432]; // 6,912 B <= 8,192 B -> 4 TGs/core!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;

        if (bucket.count <= 2u) {
            threadgroup half2*  tg_mxLut = (threadgroup half2*)tg_raw;            // 0..<1,024 B
            threadgroup ushort* tg_z0    = ((threadgroup ushort*)tg_raw) + 512u;  // 1,024..<2,560 B
            threadgroup ushort* tg_z1    = tg_z0 + 768u;                          // 2,560..<4,096 B
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
            }
            if (!singleBarrier) threadgroup_barrier(mem_flags::mem_threadgroup);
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
            const uint rowSub = laneId >> 4u; // 0..1 (`2` rows/warp)
            const uint inRow  = laneId & 15u; // 0..15 (`16` lanes/row)
            const uint blkSub = inRow >> 1u;  // 0..7 (`8` contiguous blocks)
            const uint half16 = inRow & 1u;   // 0..1 (`16` cols/lane)

            for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                const uint r = rowBase + rBase + rowSub;
                float2 acc = float2(0.0f);
                if (r < 1024u) {
                    device const uchar* rPtr = slice + ulong(r) * 408ul;
                    for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                        const uint blk = bBase + blkSub;
                        device const uchar* bp = rPtr + blk * 17u;
                        const float sc = v2_e8m0_scale(bp[16u]);
                        const uint pk0 = v2_load_u32_unaligned(bp + half16 * 8u);
                        const uint pk1 = v2_load_u32_unaligned(bp + half16 * 8u + 4u);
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

        // `count >= 3`: `BN = 64, BK = 32` (`6,784 B <= 8,192 B` SRAM -> `4` TGs/core!)
        threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;            // 0..<1,024 B
        threadgroup half*  tg_b64   = ((threadgroup half*)tg_raw) + 512u;    // [64][36] (1,024..<5,632 B)
        threadgroup half*  tg_a16m  = tg_b64 + (64u * 36u);                  // [16][36] (5,632..<6,784 B)
        for (uint i = tid; i < 256u; i += 128u) {
            tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rowBase64 = tgid.x * 64u;
        if (rowBase64 >= 1024u) return;
        const uint bRow64 = tid >> 1u;        // 0..63
        const uint bHalf  = tid & 1u;         // 0..1 (`16` cols/thread)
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
                    device const uchar* bp = slice + gRow64 * 408u + blk * 17u;
                    const half sc = half(v2_e8m0_scale(bp[16u]));
                    const uint pk0 = v2_load_u32_unaligned(bp + bHalf * 8u);
                    const uint pk1 = v2_load_u32_unaligned(bp + bHalf * 8u + 4u);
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

    kernel void v2_bimodal_moe_w1_hobbit_fast(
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
        if (bucket.count == 0u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;

        threadgroup float4 tg_raw[920]; // 14,720 B <= 16,384 B -> 2 TGs/core, 0 spill!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;

        if (bucket.count <= 2u) {
            threadgroup half4*  tg_cb = (threadgroup half4*)tg_raw;            // 0..<8,192 B
            threadgroup ushort* tg_z0 = ((threadgroup ushort*)tg_raw) + 4096u; // 8,192..<9,728 B
            threadgroup ushort* tg_z1 = tg_z0 + 768u;                          // 9,728..<11,264 B
            for (uint i = tid; i < 1024u; i += 128u) { tg_cb[i] = layerCBDev[i]; }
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
                    for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                        const uint blk = bBase + blkSub;
                        const uint kIdx = r * 24u + blk;
                        device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                        const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                        const uint g0 = half16 * 4u;
                        const uint cSub = blk * 32u + half16 * 16u;
                        float2 raw = float2(0.0f);
                        for (uint g = 0u; g < 4u; ++g) {
                            const float4 u4 = float4(tg_cb[v2_extract_hobbit_10bit(u, g0 + g)]);
                            const uint cCol = cSub + g * 4u;
                            raw.x += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z0 + cCol)));
                            if (cnt > 1u) raw.y += dot(u4, v2_bf16x4_to_f32(*(threadgroup const ulong*)(tg_z1 + cCol)));
                        }
                        acc = fma(raw, float2(sc), acc);
                    }
                }
                acc += simd_shuffle_xor(acc, 8u);
                acc += simd_shuffle_xor(acc, 4u);
                acc += simd_shuffle_xor(acc, 2u);
                acc += simd_shuffle_xor(acc, 1u);
                if (inRow == 0u && r < 1024u) {
                    device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                    if (outPtr[0] < 768u) {
                        const uint oc = outPtr[0];
                        const float oDel = float(as_type<half>(outPtr[1]));
                        acc.x += oDel * v2_bf16_to_f32(tg_z0[oc]);
                        if (cnt > 1u) acc.y += oDel * v2_bf16_to_f32(tg_z1[oc]);
                    }
                    acc *= float(*(device const half*)(slice + 550912u + r * 2u));
                    intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                    if (cnt > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                }
            }
            return;
        }

        threadgroup half4* tg_cb32 = (threadgroup half4*)tg_raw;
        threadgroup half*  tg_b32  = ((threadgroup half*)tg_raw) + 4096u;
        threadgroup half*  tg_a16  = tg_b32 + (32u * 68u);
        for (uint i = tid; i < 1024u; i += 128u) { tg_cb32[i] = layerCBDev[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bRow  = tid >> 2u;
        const uint bBlk2 = (tid & 3u) >> 1u;
        const uint bHalf = tid & 1u;
        const uint sgN0  = simdId * 8u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
            const uint rem = min(16u, bucket.count - tBase);
            for (uint nPass = 0u; nPass < 2u; ++nPass) {
                const uint rowBase32 = tgid.x * 64u + nPass * 32u;
                if (rowBase32 >= 1024u) break;
                const uint gRow = rowBase32 + bRow;
                const uint sgRowBase = rowBase32 + sgN0;
                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blkBase = 0u; blkBase < 24u; blkBase += 2u) {
                    const uint blk = blkBase + bBlk2;
                    const uint col0 = bBlk2 * 32u + bHalf * 16u;
                    const uint gStart = bHalf * 4u;
                    if (gRow < 1024u) {
                        const uint kIdx = gRow * 24u + blk;
                        device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                        const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                        for (uint g = 0u; g < 4u; ++g) {
                            const uint cIdx = v2_extract_hobbit_10bit(u, gStart + g);
                            *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(float4(tg_cb32[cIdx]) * sc);
                        }
                    } else {
                        for (uint g = 0u; g < 4u; ++g) {
                            *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(0.0h);
                        }
                    }
                    const uint aRow = tid >> 3u;
                    const uint aCol = (tid & 7u) << 3u;
                    if (aRow < rem) {
                        const uint tok = compactedPairs[bucket.startOffset + tBase + aRow] / 10u;
                        const ulong2 pk = *(device const ulong2*)(zLatentBF16 + ulong(tok) * 768ul + ulong(blkBase * 32u + aCol));
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                    } else {
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(0.0h);
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgRowBase < 1024u) {
                        for (uint kk = 0u; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> bTile, aTile;
                            simdgroup_load(bTile, &tg_b32[sgN0 * 68u + kk], 68u, ulong2(0, 0), true);
                            simdgroup_load(aTile, &tg_a16[0u * 68u + kk], 68u);
                            simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                            if (rem > 8u) {
                                simdgroup_load(aTile, &tg_a16[8u * 68u + kk], 68u);
                                simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgRowBase < 1024u) {
                    threadgroup float* sgOut = ((threadgroup float*)tg_a16) + simdId * 64u;
                    simdgroup_matrix<float, 8, 8> tiles[2] = {acc0, acc1};
                    for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                        const uint tm0 = tIdx * 8u;
                        if (tm0 >= rem) break;
                        simdgroup_store(tiles[tIdx], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint e = laneId; e < 64u; e += 32u) {
                            const uint dm = tm0 + (e >> 3u);
                            const uint gR = sgRowBase + (e & 7u);
                            if (dm < rem && gR < 1024u) {
                                const uint pr = compactedPairs[bucket.startOffset + tBase + dm];
                                float v = sgOut[e];
                                device const ushort* outPtr = (device const ushort*)(slice + 540672u + gR * 4u);
                                if (outPtr[0] < 768u) {
                                    v += float(as_type<half>(outPtr[1])) * v2_bf16_to_f32(zLatentBF16[ulong(pr / 10u) * 768ul + ulong(outPtr[0])]);
                                }
                                v *= float(*(device const half*)(slice + 550912u + gR * 2u));
                                intermOut[ulong(pr) * 1024ul + ulong(gR)] = v2_moe_nemo_sqrelu(v);
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    kernel void v2_bimodal_moe_w2_mxfp4_fast(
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
        const bool singleBarrier = ((p.flags & 1u) == 0u);

        // Exact `8,192 B` (`512 x 16 B`) SRAM -> `4` TGs/core (`16` warps/core on M2 G14G!) across ALL `count = 1..32`!
        threadgroup float4 tg_raw[512]; // 8,192 B -> 4 TGs/core!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;

        if (bucket.count <= 4u) {
            const uint cnt = bucket.count;
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            const uint p2 = (cnt > 2u) ? compactedPairs[bucket.startOffset + 2u] : p0;
            const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p0;
            const uint rowBase = tgid.x * 64u + simdId * 16u;
            const uint rowSub  = laneId >> 4u; // 0..1 (`2` rows/warp)
            const uint inRow   = laneId & 15u; // 0..15 (`16` lanes/row)
            const uint blkSub  = inRow >> 1u;  // 0..7 (`8` contiguous blocks)
            const uint half16  = inRow & 1u;   // 0..1 (`16` cols/lane)

            if (cnt == 1u) {
                threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;           // 0..<1,024 B
                threadgroup float* tg_h0    = ((threadgroup float*)tg_raw) + 256u;  // 1,024..<5,120 B
                for (uint i = tid; i < 256u; i += 128u) {
                    tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
                }
                if (!singleBarrier) threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid * 4u; i < 1024u; i += 512u) {
                    *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rowBase >= 768u) return;

                for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                    const uint r = rowBase + rBase + rowSub;
                    float acc = 0.0f;
                    if (r < 768u) {
                        device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul;
                        for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                            const uint blk = bBase + blkSub;
                            device const uchar* bp = rPtr + blk * 17u;
                            const float sc = v2_e8m0_scale(bp[16u]);
                            const uint pk0 = v2_load_u32_unaligned(bp + half16 * 8u);
                            const uint pk1 = v2_load_u32_unaligned(bp + half16 * 8u + 4u);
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
                // `cnt == 2` MXFP4: two 512-column passes (`2 x 512 x 4 B = 4 KiB`
                // activations + `1 KiB` LUT = `5 KiB <= 8 KiB` SRAM, still 4 TGs/core)
                // restore the LUT decode path instead of branchy nibble arithmetic.
                threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;            // 0..<1,024 B
                threadgroup float* tg_h0 = ((threadgroup float*)tg_raw) + 256u;      // 1,024..<3,072 B
                threadgroup float* tg_h1 = tg_h0 + 512u;                             // 3,072..<5,120 B
                for (uint i = tid; i < 256u; i += 128u) {
                    tg_mxLut[i] = half2(half(v2_e2m1_nibble(i & 15u)), half(v2_e2m1_nibble(i >> 4u)));
                }
                if (tgid.x * 64u >= 768u) return;

                float2 accRows[8];
                for (uint q = 0u; q < 8u; ++q) accRows[q] = float2(0.0f);

                for (uint halfPass = 0u; halfPass < 2u; ++halfPass) {
                    const uint colBase512 = halfPass * 512u;
                    const uint blkBase16  = halfPass * 16u;
                    for (uint i = tid * 4u; i < 512u; i += 512u) {
                        *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(colBase512 + i));
                        *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(colBase512 + i));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint q = 0u; q < 8u; ++q) {
                        const uint r = rowBase + q * 2u + rowSub;
                        if (r < 768u) {
                            device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul;
                            for (uint bSub = 0u; bSub < 16u; bSub += 8u) {
                                const uint blk = blkBase16 + bSub + blkSub;
                                device const uchar* bp = rPtr + blk * 17u;
                                const float sc = v2_e8m0_scale(bp[16u]);
                                const uint pk0 = v2_load_u32_unaligned(bp + half16 * 8u);
                                const uint pk1 = v2_load_u32_unaligned(bp + half16 * 8u + 4u);
                                const float4 u0 = float4(float2(tg_mxLut[pk0 & 255u]), float2(tg_mxLut[(pk0 >> 8u) & 255u]));
                                const float4 u1 = float4(float2(tg_mxLut[(pk0 >> 16u) & 255u]), float2(tg_mxLut[pk0 >> 24u]));
                                const float4 u2 = float4(float2(tg_mxLut[pk1 & 255u]), float2(tg_mxLut[(pk1 >> 8u) & 255u]));
                                const float4 u3 = float4(float2(tg_mxLut[(pk1 >> 16u) & 255u]), float2(tg_mxLut[pk1 >> 24u]));
                                const uint cSub = (bSub + blkSub) * 32u + half16 * 16u;
                                float2 raw;
                                raw.x = dot(u0, *(threadgroup const float4*)(tg_h0 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h0 + cSub + 4u))
                                      + dot(u2, *(threadgroup const float4*)(tg_h0 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h0 + cSub + 12u));
                                raw.y = dot(u0, *(threadgroup const float4*)(tg_h1 + cSub + 0u)) + dot(u1, *(threadgroup const float4*)(tg_h1 + cSub + 4u))
                                      + dot(u2, *(threadgroup const float4*)(tg_h1 + cSub + 8u)) + dot(u3, *(threadgroup const float4*)(tg_h1 + cSub + 12u));
                                accRows[q] = fma(raw, float2(sc), accRows[q]);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                for (uint q = 0u; q < 8u; ++q) {
                    const uint r = rowBase + q * 2u + rowSub;
                    float2 acc = accRows[q];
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
                // `cnt == 3..4` `MXFP4`: `2` `512`-col FP32 tiles (`4 x 512 x 4 B = 8,192 B` SRAM -> `4` TGs/core AND `100%` exact FP32 intermediate!)
                threadgroup float* tg_h0 = (threadgroup float*)tg_raw;  // 0..<2,048 B
                threadgroup float* tg_h1 = tg_h0 + 512u;                // 2,048..<4,096 B
                threadgroup float* tg_h2 = tg_h1 + 512u;                // 4,096..<6,144 B
                threadgroup float* tg_h3 = tg_h2 + 512u;                // 6,144..<8,192 B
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
                            device const uchar* rPtr = slice + 417792ul + ulong(r) * 544ul;
                            for (uint bSub = 0u; bSub < 16u; bSub += 8u) {
                                const uint blk = blkBase16 + bSub + blkSub;
                                device const uchar* bp = rPtr + blk * 17u;
                                const float sc = v2_e8m0_scale(bp[16u]);
                                const uint pk0 = v2_load_u32_unaligned(bp + half16 * 8u);
                                const uint pk1 = v2_load_u32_unaligned(bp + half16 * 8u + 4u);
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

        // `count >= 5`: `BN = 64, BK = 32` (`6,784 B <= 8,192 B` SRAM -> `4` TGs/core!)
        threadgroup half2* tg_mxLut = (threadgroup half2*)tg_raw;            // 0..<1,024 B
        threadgroup half*  tg_b64   = ((threadgroup half*)tg_raw) + 512u;    // [64][36] (1,024..<5,632 B)
        threadgroup half*  tg_a16m  = tg_b64 + (64u * 36u);                  // [16][36] (5,632..<6,784 B)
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
                    device const uchar* bp = slice + 417792u + gRow64 * 544u + blk * 17u;
                    const half sc = half(v2_e8m0_scale(bp[16u]));
                    const uint pk0 = v2_load_u32_unaligned(bp + bHalf * 8u);
                    const uint pk1 = v2_load_u32_unaligned(bp + bHalf * 8u + 4u);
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

    kernel void v2_bimodal_moe_w2_hobbit_fast(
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
        if (bucket.count == 0u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;

        threadgroup float4 tg_raw[1024]; // 16,384 B -> 2 TGs/core, 0 spill!
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;

        if (bucket.count <= 2u) {
            const uint cnt = bucket.count;
            const uint p0 = compactedPairs[bucket.startOffset];
            const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
            const uint rowBase = tgid.x * 64u + simdId * 16u;
            const uint rowSub  = laneId >> 4u;
            const uint inRow   = laneId & 15u;
            const uint blkSub  = inRow >> 1u;
            const uint half16  = inRow & 1u;

            threadgroup half4* tg_cb = (threadgroup half4*)tg_raw;
            threadgroup float* tg_h0 = ((threadgroup float*)tg_raw) + 2048u;
            threadgroup float* tg_h1 = tg_h0 + 1024u;
            for (uint i = tid; i < 1024u; i += 128u) { tg_cb[i] = layerCBDev[i]; }
            for (uint i = tid * 4u; i < 1024u; i += 512u) {
                *(threadgroup float4*)(tg_h0 + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
                if (cnt > 1u) *(threadgroup float4*)(tg_h1 + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rowBase >= 768u) return;

            for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
                const uint r = rowBase + rBase + rowSub;
                float2 acc = float2(0.0f);
                if (r < 768u) {
                    for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                        const uint blk = bBase + blkSub;
                        const uint kIdx = r * 32u + blk;
                        device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                        const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                        const uint g0 = half16 * 4u;
                        const uint cSub = blk * 32u + half16 * 16u;
                        float2 raw = float2(0.0f);
                        for (uint g = 0u; g < 4u; ++g) {
                            const float4 u4 = float4(tg_cb[v2_extract_hobbit_10bit(u, g0 + g)]);
                            const uint cCol = cSub + g * 4u;
                            raw.x += dot(u4, *(threadgroup const float4*)(tg_h0 + cCol));
                            if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h1 + cCol));
                        }
                        acc = fma(raw, float2(sc), acc);
                    }
                }
                acc += simd_shuffle_xor(acc, 8u);
                acc += simd_shuffle_xor(acc, 4u);
                acc += simd_shuffle_xor(acc, 2u);
                acc += simd_shuffle_xor(acc, 1u);
                if (inRow == 0u && r < 768u) {
                    device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                    if (outPtr[0] < 1024u) {
                        const float d0 = float(as_type<half>(outPtr[1]));
                        acc.x += d0 * tg_h0[outPtr[0]];
                        if (cnt > 1u) acc.y += d0 * tg_h1[outPtr[0]];
                    }
                    if (outPtr[2] < 1024u) {
                        const float d1 = float(as_type<half>(outPtr[3]));
                        acc.x += d1 * tg_h0[outPtr[2]];
                        if (cnt > 1u) acc.y += d1 * tg_h1[outPtr[2]];
                    }
                    acc *= float(*(device const half*)(slice + 552960u + r * 2u));
                    pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                    if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                }
            }
            return;
        }

        threadgroup half4* tg_cb32 = (threadgroup half4*)tg_raw;
        threadgroup half*  tg_b32  = ((threadgroup half*)tg_raw) + 4096u;
        threadgroup half*  tg_a16  = tg_b32 + (32u * 68u);
        for (uint i = tid; i < 1024u; i += 128u) { tg_cb32[i] = layerCBDev[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bRow  = tid >> 2u;
        const uint bBlk2 = (tid & 3u) >> 1u;
        const uint bHalf = tid & 1u;
        const uint sgN0  = simdId * 8u;

        for (uint tBase = 0u; tBase < bucket.count; tBase += 16u) {
            const uint rem = min(16u, bucket.count - tBase);
            for (uint nPass = 0u; nPass < 2u; ++nPass) {
                const uint rowBase32 = tgid.x * 64u + nPass * 32u;
                if (rowBase32 >= 768u) break;
                const uint gRow = rowBase32 + bRow;
                const uint sgRowBase = rowBase32 + sgN0;
                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint blkBase = 0u; blkBase < 32u; blkBase += 2u) {
                    const uint blk = blkBase + bBlk2;
                    const uint col0 = bBlk2 * 32u + bHalf * 16u;
                    const uint gStart = bHalf * 4u;
                    if (gRow < 768u) {
                        const uint kIdx = gRow * 32u + blk;
                        device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                        const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                        for (uint g = 0u; g < 4u; ++g) {
                            const uint cIdx = v2_extract_hobbit_10bit(u, gStart + g);
                            *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(float4(tg_cb32[cIdx]) * sc);
                        }
                    } else {
                        for (uint g = 0u; g < 4u; ++g) {
                            *(threadgroup half4*)(&tg_b32[bRow * 68u + col0 + g * 4u]) = half4(0.0h);
                        }
                    }
                    const uint aRow = tid >> 3u;
                    const uint aCol = (tid & 7u) << 3u;
                    if (aRow < rem) {
                        const uint pr = compactedPairs[bucket.startOffset + tBase + aRow];
                        device const float4* hPtr = (device const float4*)(intermIn + ulong(pr) * 1024ul + ulong(blkBase * 32u + aCol));
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(hPtr[0]);
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(hPtr[1]);
                    } else {
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 0u]) = half4(0.0h);
                        *(threadgroup half4*)(&tg_a16[aRow * 68u + aCol + 4u]) = half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgRowBase < 768u) {
                        for (uint kk = 0u; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> bTile, aTile;
                            simdgroup_load(bTile, &tg_b32[sgN0 * 68u + kk], 68u, ulong2(0, 0), true);
                            simdgroup_load(aTile, &tg_a16[0u * 68u + kk], 68u);
                            simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                            if (rem > 8u) {
                                simdgroup_load(aTile, &tg_a16[8u * 68u + kk], 68u);
                                simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgRowBase < 768u) {
                    threadgroup float* sgOut = ((threadgroup float*)tg_a16) + simdId * 64u;
                    simdgroup_matrix<float, 8, 8> tiles[2] = {acc0, acc1};
                    for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                        const uint tm0 = tIdx * 8u;
                        if (tm0 >= rem) break;
                        simdgroup_store(tiles[tIdx], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint e = laneId; e < 64u; e += 32u) {
                            const uint dm = tm0 + (e >> 3u);
                            const uint gR = sgRowBase + (e & 7u);
                            if (dm < rem && gR < 768u) {
                                const uint pr = compactedPairs[bucket.startOffset + tBase + dm];
                                float v = sgOut[e];
                                device const ushort* outPtr = (device const ushort*)(slice + 544768u + gR * 8u);
                                if (outPtr[0] < 1024u) v += float(as_type<half>(outPtr[1])) * intermIn[ulong(pr) * 1024ul + ulong(outPtr[0])];
                                if (outPtr[2] < 1024u) v += float(as_type<half>(outPtr[3])) * intermIn[ulong(pr) * 1024ul + ulong(outPtr[2])];
                                v *= float(*(device const half*)(slice + 552960u + gR * 2u));
                                pairLatentOut[ulong(pr) * 768ul + ulong(gR)] = v * effectiveWts[pr];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }


    // High-occupancy `HOBBIT-2D32` `count <= 2` kernels (MTP / single-token MoE hot path):
    // - `w1`: `6 KiB` float activation SRAM (4 TGs/core), direct layer-codebook L1 reads;
    // - `w2`: `8 KiB` float intermediate SRAM (4 TGs/core);
    // - 10-byte HOBBIT blocks read once as 5 ushorts and unpacked to 4 register indices (no repeated device loads),
    // - both pairs share one codebook lookup + conversion, with FP32 accumulation.
    kernel void v2_bimodal_moe_w1_hobbit_c12(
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
        if (bucket.count == 0u || bucket.count > 2u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        threadgroup float tg_z[1536];
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            *(threadgroup float4*)(tg_z + i) = v2_bf16x4_to_f32(*(device const ulong*)(z0 + i));
            if (cnt > 1u) *(threadgroup float4*)(tg_z + 768u + i) = v2_bf16x4_to_f32(*(device const ulong*)(z1 + i));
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
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 24u + blk;
                    device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    float2 raw = float2(0.0f);
                    {
                        const float4 u4 = float4(layerCBDev[idx0]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + c0 + 0u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 768u + c0 + 0u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx1]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + c0 + 4u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 768u + c0 + 4u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx2]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + c0 + 8u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 768u + c0 + 8u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx3]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + c0 + 12u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 768u + c0 + 12u));
                    }
                    acc = fma(raw, float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 1024u) {
                device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                if (outPtr[0] < 768u) {
                    const uint oc = outPtr[0];
                    const float oDel = float(as_type<half>(outPtr[1]));
                    acc.x += oDel * tg_z[oc];
                    if (cnt > 1u) acc.y += oDel * tg_z[768u + oc];
                }
                acc *= float(*(device const half*)(slice + 550912u + r * 2u));
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                if (cnt > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
            }
        }
    }

    kernel void v2_bimodal_moe_w2_hobbit_c12(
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
        if (bucket.count == 0u || bucket.count > 2u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        threadgroup float tg_h[2048];
        for (uint i = tid * 4u; i < 1024u; i += 512u) {
            *(threadgroup float4*)(tg_h + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            if (cnt > 1u) *(threadgroup float4*)(tg_h + 1024u + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float2 acc = float2(0.0f);
            if (r < 768u) {
                for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 32u + blk;
                    device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    float2 raw = float2(0.0f);
                    {
                        const float4 u4 = float4(layerCBDev[idx0]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + c0 + 0u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1024u + c0 + 0u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx1]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + c0 + 4u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1024u + c0 + 4u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx2]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + c0 + 8u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1024u + c0 + 8u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx3]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + c0 + 12u));
                        if (cnt > 1u) raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1024u + c0 + 12u));
                    }
                    acc = fma(raw, float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 768u) {
                device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                if (outPtr[0] < 1024u) {
                    const float d0 = float(as_type<half>(outPtr[1]));
                    acc.x += d0 * tg_h[outPtr[0]];
                    if (cnt > 1u) acc.y += d0 * tg_h[1024u + outPtr[0]];
                }
                if (outPtr[2] < 1024u) {
                    const float d1 = float(as_type<half>(outPtr[3]));
                    acc.x += d1 * tg_h[outPtr[2]];
                    if (cnt > 1u) acc.y += d1 * tg_h[1024u + outPtr[2]];
                }
                acc *= float(*(device const half*)(slice + 552960u + r * 2u));
                pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
            }
        }
    }

    // FP16x2 paired-math variants of the HOBBIT `count <= 2` kernels (selected by
    // `TTDD_V2_MOE_C12_HALF=1`): one half2 FMA advances both pairs for each weight.
    kernel void v2_bimodal_moe_w1_hobbit_c12_half(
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
        if (bucket.count == 0u || bucket.count > 2u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        threadgroup half2 tg_z[768];
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            const float4 f0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + i));
            const float4 f1 = (cnt > 1u) ? v2_bf16x4_to_f32(*(device const ulong*)(z1 + i)) : f0;
            *(threadgroup half2*)(tg_z + i + 0u) = half2(half(f0.x), half(f1.x));
            *(threadgroup half2*)(tg_z + i + 1u) = half2(half(f0.y), half(f1.y));
            *(threadgroup half2*)(tg_z + i + 2u) = half2(half(f0.z), half(f1.z));
            *(threadgroup half2*)(tg_z + i + 3u) = half2(half(f0.w), half(f1.w));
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
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 24u + blk;
                    device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 blockAcc = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z[c0 + 0u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z[c0 + 1u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z[c0 + 2u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z[c0 + 3u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z[c0 + 4u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z[c0 + 5u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z[c0 + 6u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z[c0 + 7u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z[c0 + 8u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z[c0 + 9u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z[c0 + 10u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z[c0 + 11u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z[c0 + 12u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z[c0 + 13u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z[c0 + 14u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z[c0 + 15u], blockAcc);
                    }
                    acc = fma(float2(blockAcc), float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 1024u) {
                device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                if (outPtr[0] < 768u) {
                    const uint oc = outPtr[0];
                    const float oDel = float(as_type<half>(outPtr[1]));
                    acc.x += oDel * float(tg_z[oc].x);
                    if (cnt > 1u) acc.y += oDel * float(tg_z[oc].y);
                }
                acc *= float(*(device const half*)(slice + 550912u + r * 2u));
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                if (cnt > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
            }
        }
    }

    kernel void v2_bimodal_moe_w2_hobbit_c12_half(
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
        if (bucket.count == 0u || bucket.count > 2u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        threadgroup half2 tg_h[1024];
        for (uint i = tid * 4u; i < 1024u; i += 512u) {
            const float4 f0 = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            const float4 f1 = (cnt > 1u)
                ? *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i)) : f0;
            *(threadgroup half2*)(tg_h + i + 0u) = half2(half(f0.x), half(f1.x));
            *(threadgroup half2*)(tg_h + i + 1u) = half2(half(f0.y), half(f1.y));
            *(threadgroup half2*)(tg_h + i + 2u) = half2(half(f0.z), half(f1.z));
            *(threadgroup half2*)(tg_h + i + 3u) = half2(half(f0.w), half(f1.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float2 acc = float2(0.0f);
            if (r < 768u) {
                for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 32u + blk;
                    device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 blockAcc = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h[c0 + 0u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h[c0 + 1u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h[c0 + 2u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h[c0 + 3u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h[c0 + 4u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h[c0 + 5u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h[c0 + 6u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h[c0 + 7u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h[c0 + 8u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h[c0 + 9u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h[c0 + 10u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h[c0 + 11u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h[c0 + 12u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h[c0 + 13u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h[c0 + 14u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h[c0 + 15u], blockAcc);
                    }
                    acc = fma(float2(blockAcc), float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 768u) {
                device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                if (outPtr[0] < 1024u) {
                    const float d0 = float(as_type<half>(outPtr[1]));
                    const uint oc = outPtr[0];
                    acc.x += d0 * float(tg_h[oc].x);
                    if (cnt > 1u) acc.y += d0 * float(tg_h[oc].y);
                }
                if (outPtr[2] < 1024u) {
                    const float d1 = float(as_type<half>(outPtr[3]));
                    const uint oc = outPtr[2];
                    acc.x += d1 * float(tg_h[oc].x);
                    if (cnt > 1u) acc.y += d1 * float(tg_h[oc].y);
                }
                acc *= float(*(device const half*)(slice + 552960u + r * 2u));
                pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
            }
        }
    }

    kernel void v2_bimodal_moe_w1_hobbit_mixed_half(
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
        if (bucket.format != 2u || p.layerCodebookIndex >= 29u || bucket.count == 0u || bucket.count > 4u) return;
        threadgroup half2 tg_z01[768];
        threadgroup half2 tg_z23[768];
        if (bucket.count >= 3u) {
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = compactedPairs[bucket.startOffset + 1u];
        const uint p2 = compactedPairs[bucket.startOffset + 2u];
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p2;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        device const ushort* z2 = zLatentBF16 + ulong(p2 / 10u) * 768ul;
        device const ushort* z3 = zLatentBF16 + ulong(p3 / 10u) * 768ul;
        threadgroup half2 tg_z01[768];
        threadgroup half2 tg_z23[768];
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            const float4 a0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + i));
            const float4 a1 = v2_bf16x4_to_f32(*(device const ulong*)(z1 + i));
            const float4 a2 = v2_bf16x4_to_f32(*(device const ulong*)(z2 + i));
            const float4 a3 = (cnt > 3u) ? v2_bf16x4_to_f32(*(device const ulong*)(z3 + i)) : float4(0.0f);
            tg_z01[i + 0u] = half2(half(a0.x), half(a1.x));
            tg_z01[i + 1u] = half2(half(a0.y), half(a1.y));
            tg_z01[i + 2u] = half2(half(a0.z), half(a1.z));
            tg_z01[i + 3u] = half2(half(a0.w), half(a1.w));
            tg_z23[i + 0u] = half2(half(a2.x), half(a3.x));
            tg_z23[i + 1u] = half2(half(a2.y), half(a3.y));
            tg_z23[i + 2u] = half2(half(a2.z), half(a3.z));
            tg_z23[i + 3u] = half2(half(a2.w), half(a3.w));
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
            float4 acc = float4(0.0f);
            if (r < 1024u) {
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 24u + blk;
                    device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 a01 = half2(0.0h);
                    half2 a23 = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 0u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 0u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 1u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 1u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 2u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 2u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 3u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 3u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 4u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 4u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 5u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 5u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 6u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 6u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 7u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 7u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 8u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 8u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 9u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 9u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 10u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 10u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 11u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 11u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 12u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 12u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 13u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 13u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 14u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 14u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 15u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 15u], a23);
                    }
                    const float2 f01 = float2(a01);
                    const float2 f23 = float2(a23);
                    acc = fma(float4(f01.x, f01.y, f23.x, f23.y), float4(sc), acc);
                }
            }
            acc.x += simd_shuffle_xor(acc.x, 8u); acc.y += simd_shuffle_xor(acc.y, 8u);
            acc.z += simd_shuffle_xor(acc.z, 8u); acc.w += simd_shuffle_xor(acc.w, 8u);
            acc.x += simd_shuffle_xor(acc.x, 4u); acc.y += simd_shuffle_xor(acc.y, 4u);
            acc.z += simd_shuffle_xor(acc.z, 4u); acc.w += simd_shuffle_xor(acc.w, 4u);
            acc.x += simd_shuffle_xor(acc.x, 2u); acc.y += simd_shuffle_xor(acc.y, 2u);
            acc.z += simd_shuffle_xor(acc.z, 2u); acc.w += simd_shuffle_xor(acc.w, 2u);
            acc.x += simd_shuffle_xor(acc.x, 1u); acc.y += simd_shuffle_xor(acc.y, 1u);
            acc.z += simd_shuffle_xor(acc.z, 1u); acc.w += simd_shuffle_xor(acc.w, 1u);
            if (inRow == 0u && r < 1024u) {
                device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                if (outPtr[0] < 768u) {
                    const uint oc = outPtr[0];
                    const float oDel = float(as_type<half>(outPtr[1]));
                    acc.x += oDel * float(tg_z01[oc].x);
                    acc.y += oDel * float(tg_z01[oc].y);
                    acc.z += oDel * float(tg_z23[oc].x);
                    if (cnt > 3u) acc.w += oDel * float(tg_z23[oc].y);
                }
                const float gain = float(*(device const half*)(slice + 550912u + r * 2u));
                acc *= gain;
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                intermOut[ulong(p2) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.z);
                if (cnt > 3u) intermOut[ulong(p3) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.w);
            }
        }
        } else {
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        threadgroup half2 tg_z01[768];
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            const float4 f0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + i));
            const float4 f1 = (cnt > 1u) ? v2_bf16x4_to_f32(*(device const ulong*)(z1 + i)) : f0;
            *(threadgroup half2*)(tg_z01 + i + 0u) = half2(half(f0.x), half(f1.x));
            *(threadgroup half2*)(tg_z01 + i + 1u) = half2(half(f0.y), half(f1.y));
            *(threadgroup half2*)(tg_z01 + i + 2u) = half2(half(f0.z), half(f1.z));
            *(threadgroup half2*)(tg_z01 + i + 3u) = half2(half(f0.w), half(f1.w));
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
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 24u + blk;
                    device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 blockAcc = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z01[c0 + 0u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z01[c0 + 1u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z01[c0 + 2u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z01[c0 + 3u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z01[c0 + 4u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z01[c0 + 5u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z01[c0 + 6u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z01[c0 + 7u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z01[c0 + 8u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z01[c0 + 9u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z01[c0 + 10u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z01[c0 + 11u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        blockAcc = fma(half2(u4.x, u4.x), tg_z01[c0 + 12u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_z01[c0 + 13u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_z01[c0 + 14u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_z01[c0 + 15u], blockAcc);
                    }
                    acc = fma(float2(blockAcc), float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 1024u) {
                device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                if (outPtr[0] < 768u) {
                    const uint oc = outPtr[0];
                    const float oDel = float(as_type<half>(outPtr[1]));
                    acc.x += oDel * float(tg_z01[oc].x);
                    if (cnt > 1u) acc.y += oDel * float(tg_z01[oc].y);
                }
                acc *= float(*(device const half*)(slice + 550912u + r * 2u));
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                if (cnt > 1u) intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
            }
        }
        }
    }
    kernel void v2_bimodal_moe_w2_hobbit_mixed_half(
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
        if (bucket.format != 2u || p.layerCodebookIndex >= 29u || bucket.count == 0u || bucket.count > 4u) return;
        threadgroup half2 tg_h01[1024];
        threadgroup half2 tg_h23[1024];
        if (bucket.count >= 3u) {
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = compactedPairs[bucket.startOffset + 1u];
        const uint p2 = compactedPairs[bucket.startOffset + 2u];
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p2;
        threadgroup half2 tg_h01[1024];
        threadgroup half2 tg_h23[1024];
        for (uint i = tid * 4u; i < 1024u; i += 512u) {
            const float4 a0 = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            const float4 a1 = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
            const float4 a2 = *(device const float4*)(intermIn + ulong(p2) * 1024ul + ulong(i));
            const float4 a3 = (cnt > 3u)
                ? *(device const float4*)(intermIn + ulong(p3) * 1024ul + ulong(i))
                : float4(0.0f);
            tg_h01[i + 0u] = half2(half(a0.x), half(a1.x));
            tg_h01[i + 1u] = half2(half(a0.y), half(a1.y));
            tg_h01[i + 2u] = half2(half(a0.z), half(a1.z));
            tg_h01[i + 3u] = half2(half(a0.w), half(a1.w));
            tg_h23[i + 0u] = half2(half(a2.x), half(a3.x));
            tg_h23[i + 1u] = half2(half(a2.y), half(a3.y));
            tg_h23[i + 2u] = half2(half(a2.z), half(a3.z));
            tg_h23[i + 3u] = half2(half(a2.w), half(a3.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float4 acc = float4(0.0f);
            if (r < 768u) {
                for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 32u + blk;
                    device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 a01 = half2(0.0h);
                    half2 a23 = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 0u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 0u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 1u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 1u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 2u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 2u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 3u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 3u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 4u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 4u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 5u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 5u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 6u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 6u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 7u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 7u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 8u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 8u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 9u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 9u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 10u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 10u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 11u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 11u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 12u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 12u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 13u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 13u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 14u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 14u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 15u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 15u], a23);
                    }
                    const float2 f01 = float2(a01);
                    const float2 f23 = float2(a23);
                    acc = fma(float4(f01.x, f01.y, f23.x, f23.y), float4(sc), acc);
                }
            }
            acc.x += simd_shuffle_xor(acc.x, 8u); acc.y += simd_shuffle_xor(acc.y, 8u);
            acc.z += simd_shuffle_xor(acc.z, 8u); acc.w += simd_shuffle_xor(acc.w, 8u);
            acc.x += simd_shuffle_xor(acc.x, 4u); acc.y += simd_shuffle_xor(acc.y, 4u);
            acc.z += simd_shuffle_xor(acc.z, 4u); acc.w += simd_shuffle_xor(acc.w, 4u);
            acc.x += simd_shuffle_xor(acc.x, 2u); acc.y += simd_shuffle_xor(acc.y, 2u);
            acc.z += simd_shuffle_xor(acc.z, 2u); acc.w += simd_shuffle_xor(acc.w, 2u);
            acc.x += simd_shuffle_xor(acc.x, 1u); acc.y += simd_shuffle_xor(acc.y, 1u);
            acc.z += simd_shuffle_xor(acc.z, 1u); acc.w += simd_shuffle_xor(acc.w, 1u);
            if (inRow == 0u && r < 768u) {
                device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                if (outPtr[0] < 1024u) {
                    const float d0 = float(as_type<half>(outPtr[1]));
                    const uint oc = outPtr[0];
                    acc.x += d0 * float(tg_h01[oc].x);
                    acc.y += d0 * float(tg_h01[oc].y);
                    acc.z += d0 * float(tg_h23[oc].x);
                    if (cnt > 3u) acc.w += d0 * float(tg_h23[oc].y);
                }
                if (outPtr[2] < 1024u) {
                    const float d1 = float(as_type<half>(outPtr[3]));
                    const uint oc = outPtr[2];
                    acc.x += d1 * float(tg_h01[oc].x);
                    acc.y += d1 * float(tg_h01[oc].y);
                    acc.z += d1 * float(tg_h23[oc].x);
                    if (cnt > 3u) acc.w += d1 * float(tg_h23[oc].y);
                }
                const float gain = float(*(device const half*)(slice + 552960u + r * 2u));
                acc *= gain;
                pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                pairLatentOut[ulong(p2) * 768ul + ulong(r)] = acc.z * effectiveWts[p2];
                if (cnt > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = acc.w * effectiveWts[p3];
            }
        }
        } else {
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = (cnt > 1u) ? compactedPairs[bucket.startOffset + 1u] : p0;
        threadgroup half2 tg_h01[1024];
        for (uint i = tid * 4u; i < 1024u; i += 512u) {
            const float4 f0 = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            const float4 f1 = (cnt > 1u)
                ? *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i)) : f0;
            *(threadgroup half2*)(tg_h01 + i + 0u) = half2(half(f0.x), half(f1.x));
            *(threadgroup half2*)(tg_h01 + i + 1u) = half2(half(f0.y), half(f1.y));
            *(threadgroup half2*)(tg_h01 + i + 2u) = half2(half(f0.z), half(f1.z));
            *(threadgroup half2*)(tg_h01 + i + 3u) = half2(half(f0.w), half(f1.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float2 acc = float2(0.0f);
            if (r < 768u) {
                for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 32u + blk;
                    device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 blockAcc = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h01[c0 + 0u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h01[c0 + 1u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h01[c0 + 2u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h01[c0 + 3u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h01[c0 + 4u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h01[c0 + 5u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h01[c0 + 6u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h01[c0 + 7u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h01[c0 + 8u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h01[c0 + 9u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h01[c0 + 10u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h01[c0 + 11u], blockAcc);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        blockAcc = fma(half2(u4.x, u4.x), tg_h01[c0 + 12u], blockAcc);
                        blockAcc = fma(half2(u4.y, u4.y), tg_h01[c0 + 13u], blockAcc);
                        blockAcc = fma(half2(u4.z, u4.z), tg_h01[c0 + 14u], blockAcc);
                        blockAcc = fma(half2(u4.w, u4.w), tg_h01[c0 + 15u], blockAcc);
                    }
                    acc = fma(float2(blockAcc), float2(sc), acc);
                }
            }
            acc += simd_shuffle_xor(acc, 8u);
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (inRow == 0u && r < 768u) {
                device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                if (outPtr[0] < 1024u) {
                    const float d0 = float(as_type<half>(outPtr[1]));
                    const uint oc = outPtr[0];
                    acc.x += d0 * float(tg_h01[oc].x);
                    if (cnt > 1u) acc.y += d0 * float(tg_h01[oc].y);
                }
                if (outPtr[2] < 1024u) {
                    const float d1 = float(as_type<half>(outPtr[3]));
                    const uint oc = outPtr[2];
                    acc.x += d1 * float(tg_h01[oc].x);
                    if (cnt > 1u) acc.y += d1 * float(tg_h01[oc].y);
                }
                acc *= float(*(device const half*)(slice + 552960u + r * 2u));
                pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                if (cnt > 1u) pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
            }
        }
        }
    }

    // HOBBIT count 3..4 scalar FP32-accumulation path (M <= 4 hops; replaces slow MMA).
    kernel void v2_bimodal_moe_w1_hobbit_c4(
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
        if (bucket.count < 3u || bucket.count > 4u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = compactedPairs[bucket.startOffset + 1u];
        const uint p2 = compactedPairs[bucket.startOffset + 2u];
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p2;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        device const ushort* z2 = zLatentBF16 + ulong(p2 / 10u) * 768ul;
        device const ushort* z3 = zLatentBF16 + ulong(p3 / 10u) * 768ul;
        threadgroup float tg_z[3072];
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            *(threadgroup float4*)(tg_z + 0u * 768u + i) = v2_bf16x4_to_f32(*(device const ulong*)(z0 + i));
            *(threadgroup float4*)(tg_z + 1u * 768u + i) = v2_bf16x4_to_f32(*(device const ulong*)(z1 + i));
            *(threadgroup float4*)(tg_z + 2u * 768u + i) = v2_bf16x4_to_f32(*(device const ulong*)(z2 + i));
            if (cnt > 3u) {
                *(threadgroup float4*)(tg_z + 3u * 768u + i) = v2_bf16x4_to_f32(*(device const ulong*)(z3 + i));
            } else {
                *(threadgroup float4*)(tg_z + 3u * 768u + i) = float4(0.0f);
            }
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
            float4 acc = float4(0.0f);
            if (r < 1024u) {
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 24u + blk;
                    device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    float4 raw = float4(0.0f);
                    {
                        const float4 u4 = float4(layerCBDev[idx0]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + 0u * 768u + c0 + 0u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 1u * 768u + c0 + 0u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_z + 2u * 768u + c0 + 0u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_z + 3u * 768u + c0 + 0u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx1]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + 0u * 768u + c0 + 4u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 1u * 768u + c0 + 4u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_z + 2u * 768u + c0 + 4u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_z + 3u * 768u + c0 + 4u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx2]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + 0u * 768u + c0 + 8u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 1u * 768u + c0 + 8u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_z + 2u * 768u + c0 + 8u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_z + 3u * 768u + c0 + 8u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx3]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_z + 0u * 768u + c0 + 12u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_z + 1u * 768u + c0 + 12u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_z + 2u * 768u + c0 + 12u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_z + 3u * 768u + c0 + 12u));
                    }
                    acc = fma(raw, float4(sc), acc);
                }
            }
            acc.x += simd_shuffle_xor(acc.x, 8u); acc.y += simd_shuffle_xor(acc.y, 8u);
            acc.z += simd_shuffle_xor(acc.z, 8u); acc.w += simd_shuffle_xor(acc.w, 8u);
            acc.x += simd_shuffle_xor(acc.x, 4u); acc.y += simd_shuffle_xor(acc.y, 4u);
            acc.z += simd_shuffle_xor(acc.z, 4u); acc.w += simd_shuffle_xor(acc.w, 4u);
            acc.x += simd_shuffle_xor(acc.x, 2u); acc.y += simd_shuffle_xor(acc.y, 2u);
            acc.z += simd_shuffle_xor(acc.z, 2u); acc.w += simd_shuffle_xor(acc.w, 2u);
            acc.x += simd_shuffle_xor(acc.x, 1u); acc.y += simd_shuffle_xor(acc.y, 1u);
            acc.z += simd_shuffle_xor(acc.z, 1u); acc.w += simd_shuffle_xor(acc.w, 1u);
            if (inRow == 0u && r < 1024u) {
                device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                if (outPtr[0] < 768u) {
                    const uint oc = outPtr[0];
                    const float oDel = float(as_type<half>(outPtr[1]));
                    acc.x += oDel * tg_z[0u * 768u + oc];
                    acc.y += oDel * tg_z[1u * 768u + oc];
                    acc.z += oDel * tg_z[2u * 768u + oc];
                    if (cnt > 3u) acc.w += oDel * tg_z[3u * 768u + oc];
                }
                const float gain = float(*(device const half*)(slice + 550912u + r * 2u));
                acc *= gain;
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                intermOut[ulong(p2) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.z);
                if (cnt > 3u) intermOut[ulong(p3) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.w);
            }
        }
    }

    kernel void v2_bimodal_moe_w2_hobbit_c4(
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
        if (bucket.count < 3u || bucket.count > 4u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = compactedPairs[bucket.startOffset + 1u];
        const uint p2 = compactedPairs[bucket.startOffset + 2u];
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p2;
        threadgroup float tg_h[4096];
        for (uint i = tid * 4u; i < 1024u; i += 512u) {
            *(threadgroup float4*)(tg_h + 0u * 1024u + i) = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            *(threadgroup float4*)(tg_h + 1u * 1024u + i) = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
            *(threadgroup float4*)(tg_h + 2u * 1024u + i) = *(device const float4*)(intermIn + ulong(p2) * 1024ul + ulong(i));
            if (cnt > 3u) {
                *(threadgroup float4*)(tg_h + 3u * 1024u + i) = *(device const float4*)(intermIn + ulong(p3) * 1024ul + ulong(i));
            } else {
                *(threadgroup float4*)(tg_h + 3u * 1024u + i) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float4 acc = float4(0.0f);
            if (r < 768u) {
                for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 32u + blk;
                    device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    float4 raw = float4(0.0f);
                    {
                        const float4 u4 = float4(layerCBDev[idx0]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + 0u * 1024u + c0 + 0u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1u * 1024u + c0 + 0u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_h + 2u * 1024u + c0 + 0u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_h + 3u * 1024u + c0 + 0u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx1]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + 0u * 1024u + c0 + 4u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1u * 1024u + c0 + 4u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_h + 2u * 1024u + c0 + 4u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_h + 3u * 1024u + c0 + 4u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx2]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + 0u * 1024u + c0 + 8u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1u * 1024u + c0 + 8u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_h + 2u * 1024u + c0 + 8u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_h + 3u * 1024u + c0 + 8u));
                    }
                    {
                        const float4 u4 = float4(layerCBDev[idx3]);
                        raw.x += dot(u4, *(threadgroup const float4*)(tg_h + 0u * 1024u + c0 + 12u));
                        raw.y += dot(u4, *(threadgroup const float4*)(tg_h + 1u * 1024u + c0 + 12u));
                        raw.z += dot(u4, *(threadgroup const float4*)(tg_h + 2u * 1024u + c0 + 12u));
                        if (cnt > 3u) raw.w += dot(u4, *(threadgroup const float4*)(tg_h + 3u * 1024u + c0 + 12u));
                    }
                    acc = fma(raw, float4(sc), acc);
                }
            }
            acc.x += simd_shuffle_xor(acc.x, 8u); acc.y += simd_shuffle_xor(acc.y, 8u);
            acc.z += simd_shuffle_xor(acc.z, 8u); acc.w += simd_shuffle_xor(acc.w, 8u);
            acc.x += simd_shuffle_xor(acc.x, 4u); acc.y += simd_shuffle_xor(acc.y, 4u);
            acc.z += simd_shuffle_xor(acc.z, 4u); acc.w += simd_shuffle_xor(acc.w, 4u);
            acc.x += simd_shuffle_xor(acc.x, 2u); acc.y += simd_shuffle_xor(acc.y, 2u);
            acc.z += simd_shuffle_xor(acc.z, 2u); acc.w += simd_shuffle_xor(acc.w, 2u);
            acc.x += simd_shuffle_xor(acc.x, 1u); acc.y += simd_shuffle_xor(acc.y, 1u);
            acc.z += simd_shuffle_xor(acc.z, 1u); acc.w += simd_shuffle_xor(acc.w, 1u);
            if (inRow == 0u && r < 768u) {
                device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                if (outPtr[0] < 1024u) {
                    const float d0 = float(as_type<half>(outPtr[1]));
                    const uint oc = outPtr[0];
                    acc.x += d0 * tg_h[0u * 1024u + oc];
                    acc.y += d0 * tg_h[1u * 1024u + oc];
                    acc.z += d0 * tg_h[2u * 1024u + oc];
                    if (cnt > 3u) acc.w += d0 * tg_h[3u * 1024u + oc];
                }
                if (outPtr[2] < 1024u) {
                    const float d1 = float(as_type<half>(outPtr[3]));
                    const uint oc = outPtr[2];
                    acc.x += d1 * tg_h[0u * 1024u + oc];
                    acc.y += d1 * tg_h[1u * 1024u + oc];
                    acc.z += d1 * tg_h[2u * 1024u + oc];
                    if (cnt > 3u) acc.w += d1 * tg_h[3u * 1024u + oc];
                }
                const float gain = float(*(device const half*)(slice + 552960u + r * 2u));
                acc *= gain;
                pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                pairLatentOut[ulong(p2) * 768ul + ulong(r)] = acc.z * effectiveWts[p2];
                if (cnt > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = acc.w * effectiveWts[p3];
            }
        }
    }

    // Deterministic rank ownership compaction for M<=4 HOBBIT MoE:
    // sorts active buckets by (count desc, expertID asc), keeps positions
    // `pos % 4 == rankIndex` compacted at `pos / 4`, and zeroes effective
    // weights of non-owned pairs so `combine_top10` skips stale outputs.
    kernel void v2_moe_rank_compact_512_balanced(
        device V2ActiveExpertBucket* activeBuckets [[buffer(0)]],
        device const uint*           compactedPairs [[buffer(1)]],
        device float*                effectiveWts  [[buffer(2)]],
        device uint*                 outNumActive   [[buffer(3)]],
        constant uint&               rankIndex      [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        threadgroup V2ActiveExpertBucket tg_all[321];
        threadgroup uint tg_costByPos[321];
        threadgroup uint tg_ownerByPos[321];
        const uint numAct = min(outNumActive[0], 320u);
        if (tid < numAct) tg_all[tid] = activeBuckets[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < numAct) {
            const V2ActiveExpertBucket b = tg_all[tid];
            uint pos = 0u;
            for (uint j = 0u; j < numAct; ++j) {
                const V2ActiveExpertBucket o = tg_all[j];
                if (o.count > b.count || (o.count == b.count && o.expertID < b.expertID)) pos += 1u;
            }
            tg_costByPos[pos] = (b.count >= 3u) ? 8u : 5u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint loads[4] = {0u, 0u, 0u, 0u};
            for (uint p = 0u; p < numAct; ++p) {
                uint best = 0u;
                for (uint r = 1u; r < 4u; ++r) {
                    if (loads[r] < loads[best]) best = r;
                }
                loads[best] += tg_costByPos[p];
                if (tid == 0u) tg_ownerByPos[p] = best;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ownedCount = 0u;
        if (tid == 0u) {
            for (uint p = 0u; p < numAct; ++p) {
                if (tg_ownerByPos[p] == rankIndex) ownedCount += 1u;
            }
            const uint gridHeight = max(ownedCount, 1u);
            outNumActive[2] = 16u;
            outNumActive[3] = gridHeight;
            outNumActive[4] = 1u;
            outNumActive[5] = 12u;
            outNumActive[6] = gridHeight;
            outNumActive[7] = 1u;
            if (ownedCount == 0u) {
                V2ActiveExpertBucket emptyB;
                emptyB.expertID = 0u;
                emptyB.format = 0u;
                emptyB.startOffset = 0u;
                emptyB.count = 0u;
                emptyB.pad = 0u;
                emptyB.arenaByteOffset = 0ul;
                activeBuckets[0] = emptyB;
            }
        }
        if (tid < numAct) {
            const V2ActiveExpertBucket b = tg_all[tid];
            uint pos = 0u;
            for (uint j = 0u; j < numAct; ++j) {
                const V2ActiveExpertBucket o = tg_all[j];
                if (o.count > b.count || (o.count == b.count && o.expertID < b.expertID)) pos += 1u;
            }
            const bool owned = (tg_ownerByPos[pos] == rankIndex);
            if (owned) {
                uint outIdx = 0u;
                for (uint p = 0u; p < pos; ++p) {
                    if (tg_ownerByPos[p] == rankIndex) outIdx += 1u;
                }
                activeBuckets[outIdx] = b;
            } else {
                for (uint pi = 0u; pi < b.count; ++pi) {
                    effectiveWts[compactedPairs[b.startOffset + pi]] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }

    kernel void v2_moe_rank_compact_512(
        device V2ActiveExpertBucket* activeBuckets [[buffer(0)]],
        device const uint*           compactedPairs [[buffer(1)]],
        device float*                effectiveWts  [[buffer(2)]],
        device uint*                 outNumActive   [[buffer(3)]],
        constant uint&               rankIndex      [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        threadgroup V2ActiveExpertBucket tg_all[321];
        const uint numAct = min(outNumActive[0], 320u);
        if (tid < numAct) tg_all[tid] = activeBuckets[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c4Count = 0u;
        for (uint j = 0u; j < numAct; ++j) {
            if (tg_all[j].count >= 3u) c4Count += 1u;
        }
        const uint c12Count = numAct - c4Count;
        const bool mixedKinds = (c4Count > 0u && c12Count > 0u);
        uint ownedCount = 0u;
        if (mixedKinds) {
            if (rankIndex < 2u) {
                ownedCount = (rankIndex == 0u) ? ((c4Count + 1u) / 2u) : (c4Count / 2u);
            } else {
                const uint rr = rankIndex - 2u;
                ownedCount = (rr == 0u) ? ((c12Count + 1u) / 2u) : (c12Count / 2u);
            }
        } else {
            const uint total = (c4Count > 0u) ? c4Count : c12Count;
            ownedCount = (total > rankIndex) ? ((total - rankIndex + 3u) / 4u) : 0u;
        }
        const uint gridHeight = max(ownedCount, 1u);
        if (tid == 0u) {
            outNumActive[2] = 16u;
            outNumActive[3] = gridHeight;
            outNumActive[4] = 1u;
            outNumActive[5] = 12u;
            outNumActive[6] = gridHeight;
            outNumActive[7] = 1u;
            if (ownedCount == 0u) {
                V2ActiveExpertBucket emptyB;
                emptyB.expertID = 0u;
                emptyB.format = 0u;
                emptyB.startOffset = 0u;
                emptyB.count = 0u;
                emptyB.pad = 0u;
                emptyB.arenaByteOffset = 0ul;
                activeBuckets[0] = emptyB;
            }
        }
        if (tid < numAct) {
            const V2ActiveExpertBucket b = tg_all[tid];
            uint pos = 0u;
            for (uint j = 0u; j < numAct; ++j) {
                const V2ActiveExpertBucket o = tg_all[j];
                if (o.count > b.count || (o.count == b.count && o.expertID < b.expertID)) {
                    pos += 1u;
                }
            }
            bool owned = false;
            uint outIdx = 0u;
            if (mixedKinds) {
                if (b.count >= 3u) {
                    owned = (rankIndex < 2u) && ((pos & 1u) == rankIndex);
                    outIdx = pos >> 1u;
                } else {
                    const uint c12Index = pos - c4Count;
                    owned = (rankIndex >= 2u) && ((c12Index & 1u) == (rankIndex - 2u));
                    outIdx = c12Index >> 1u;
                }
            } else {
                owned = ((pos & 3u) == rankIndex);
                outIdx = pos >> 2u;
            }
            if (owned) {
                activeBuckets[outIdx] = b;
            } else {
                for (uint pi = 0u; pi < b.count; ++pi) {
                    effectiveWts[compactedPairs[b.startOffset + pi]] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }

    // FP16x2 paired-math versions of the HOBBIT c4 kernels (tokens 0/1 and 2/3 packed in half2).
    kernel void v2_bimodal_moe_w1_hobbit_c4_half(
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
        if (bucket.count < 3u || bucket.count > 4u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = compactedPairs[bucket.startOffset + 1u];
        const uint p2 = compactedPairs[bucket.startOffset + 2u];
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p2;
        device const ushort* z0 = zLatentBF16 + ulong(p0 / 10u) * 768ul;
        device const ushort* z1 = zLatentBF16 + ulong(p1 / 10u) * 768ul;
        device const ushort* z2 = zLatentBF16 + ulong(p2 / 10u) * 768ul;
        device const ushort* z3 = zLatentBF16 + ulong(p3 / 10u) * 768ul;
        threadgroup half2 tg_z01[768];
        threadgroup half2 tg_z23[768];
        for (uint i = tid * 4u; i < 768u; i += 512u) {
            const float4 a0 = v2_bf16x4_to_f32(*(device const ulong*)(z0 + i));
            const float4 a1 = v2_bf16x4_to_f32(*(device const ulong*)(z1 + i));
            const float4 a2 = v2_bf16x4_to_f32(*(device const ulong*)(z2 + i));
            const float4 a3 = (cnt > 3u) ? v2_bf16x4_to_f32(*(device const ulong*)(z3 + i)) : float4(0.0f);
            tg_z01[i + 0u] = half2(half(a0.x), half(a1.x));
            tg_z01[i + 1u] = half2(half(a0.y), half(a1.y));
            tg_z01[i + 2u] = half2(half(a0.z), half(a1.z));
            tg_z01[i + 3u] = half2(half(a0.w), half(a1.w));
            tg_z23[i + 0u] = half2(half(a2.x), half(a3.x));
            tg_z23[i + 1u] = half2(half(a2.y), half(a3.y));
            tg_z23[i + 2u] = half2(half(a2.z), half(a3.z));
            tg_z23[i + 3u] = half2(half(a2.w), half(a3.w));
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
            float4 acc = float4(0.0f);
            if (r < 1024u) {
                for (uint bBase = 0u; bBase < 24u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 24u + blk;
                    device const ushort* u = (device const ushort*)(slice + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[491520u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 a01 = half2(0.0h);
                    half2 a23 = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 0u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 0u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 1u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 1u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 2u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 2u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 3u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 3u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 4u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 4u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 5u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 5u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 6u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 6u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 7u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 7u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 8u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 8u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 9u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 9u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 10u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 10u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 11u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 11u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        a01 = fma(half2(u4.x, u4.x), tg_z01[c0 + 12u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_z23[c0 + 12u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_z01[c0 + 13u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_z23[c0 + 13u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_z01[c0 + 14u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_z23[c0 + 14u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_z01[c0 + 15u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_z23[c0 + 15u], a23);
                    }
                    const float2 f01 = float2(a01);
                    const float2 f23 = float2(a23);
                    acc = fma(float4(f01.x, f01.y, f23.x, f23.y), float4(sc), acc);
                }
            }
            acc.x += simd_shuffle_xor(acc.x, 8u); acc.y += simd_shuffle_xor(acc.y, 8u);
            acc.z += simd_shuffle_xor(acc.z, 8u); acc.w += simd_shuffle_xor(acc.w, 8u);
            acc.x += simd_shuffle_xor(acc.x, 4u); acc.y += simd_shuffle_xor(acc.y, 4u);
            acc.z += simd_shuffle_xor(acc.z, 4u); acc.w += simd_shuffle_xor(acc.w, 4u);
            acc.x += simd_shuffle_xor(acc.x, 2u); acc.y += simd_shuffle_xor(acc.y, 2u);
            acc.z += simd_shuffle_xor(acc.z, 2u); acc.w += simd_shuffle_xor(acc.w, 2u);
            acc.x += simd_shuffle_xor(acc.x, 1u); acc.y += simd_shuffle_xor(acc.y, 1u);
            acc.z += simd_shuffle_xor(acc.z, 1u); acc.w += simd_shuffle_xor(acc.w, 1u);
            if (inRow == 0u && r < 1024u) {
                device const ushort* outPtr = (device const ushort*)(slice + 540672u + r * 4u);
                if (outPtr[0] < 768u) {
                    const uint oc = outPtr[0];
                    const float oDel = float(as_type<half>(outPtr[1]));
                    acc.x += oDel * float(tg_z01[oc].x);
                    acc.y += oDel * float(tg_z01[oc].y);
                    acc.z += oDel * float(tg_z23[oc].x);
                    if (cnt > 3u) acc.w += oDel * float(tg_z23[oc].y);
                }
                const float gain = float(*(device const half*)(slice + 550912u + r * 2u));
                acc *= gain;
                intermOut[ulong(p0) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.x);
                intermOut[ulong(p1) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.y);
                intermOut[ulong(p2) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.z);
                if (cnt > 3u) intermOut[ulong(p3) * 1024ul + ulong(r)] = v2_moe_nemo_sqrelu(acc.w);
            }
        }
    }

    kernel void v2_bimodal_moe_w2_hobbit_c4_half(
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
        if (bucket.count < 3u || bucket.count > 4u || bucket.format != 2u || p.layerCodebookIndex >= 29u) return;
        device const uchar* slice = expertArena + bucket.arenaByteOffset;
        device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * 1024ul;
        const uint cnt = bucket.count;
        const uint p0 = compactedPairs[bucket.startOffset];
        const uint p1 = compactedPairs[bucket.startOffset + 1u];
        const uint p2 = compactedPairs[bucket.startOffset + 2u];
        const uint p3 = (cnt > 3u) ? compactedPairs[bucket.startOffset + 3u] : p2;
        threadgroup half2 tg_h01[1024];
        threadgroup half2 tg_h23[1024];
        for (uint i = tid * 4u; i < 1024u; i += 512u) {
            const float4 a0 = *(device const float4*)(intermIn + ulong(p0) * 1024ul + ulong(i));
            const float4 a1 = *(device const float4*)(intermIn + ulong(p1) * 1024ul + ulong(i));
            const float4 a2 = *(device const float4*)(intermIn + ulong(p2) * 1024ul + ulong(i));
            const float4 a3 = (cnt > 3u)
                ? *(device const float4*)(intermIn + ulong(p3) * 1024ul + ulong(i))
                : float4(0.0f);
            tg_h01[i + 0u] = half2(half(a0.x), half(a1.x));
            tg_h01[i + 1u] = half2(half(a0.y), half(a1.y));
            tg_h01[i + 2u] = half2(half(a0.z), half(a1.z));
            tg_h01[i + 3u] = half2(half(a0.w), half(a1.w));
            tg_h23[i + 0u] = half2(half(a2.x), half(a3.x));
            tg_h23[i + 1u] = half2(half(a2.y), half(a3.y));
            tg_h23[i + 2u] = half2(half(a2.z), half(a3.z));
            tg_h23[i + 3u] = half2(half(a2.w), half(a3.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rowBase = tgid.x * 64u + simdId * 16u;
        if (rowBase >= 768u) return;
        const uint rowSub = laneId >> 4u;
        const uint inRow  = laneId & 15u;
        const uint blkSub = inRow >> 1u;
        const uint half16 = inRow & 1u;

        for (uint rBase = 0u; rBase < 16u; rBase += 2u) {
            const uint r = rowBase + rBase + rowSub;
            float4 acc = float4(0.0f);
            if (r < 768u) {
                for (uint bBase = 0u; bBase < 32u; bBase += 8u) {
                    const uint blk = bBase + blkSub;
                    const uint kIdx = r * 32u + blk;
                    device const ushort* u = (device const ushort*)(slice + 245760u + kIdx * 10u);
                    const ushort w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3], w4 = u[4];
                    const ulong lo = ulong(w0) | (ulong(w1) << 16u) | (ulong(w2) << 32u) | (ulong(w3) << 48u);
                    const ulong word = (half16 == 0u) ? lo : ((lo >> 40u) | (ulong(w4) << 24u));
                    const uint idx0 = uint(word & 1023u);
                    const uint idx1 = uint((word >> 10u) & 1023u);
                    const uint idx2 = uint((word >> 20u) & 1023u);
                    const uint idx3 = uint((word >> 30u) & 1023u);
                    const float sc = v2_e8m0_scale(slice[516096u + kIdx]);
                    const uint c0 = blk * 32u + half16 * 16u;
                    half2 a01 = half2(0.0h);
                    half2 a23 = half2(0.0h);
                    {
                        const half4 u4 = layerCBDev[idx0];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 0u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 0u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 1u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 1u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 2u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 2u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 3u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 3u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx1];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 4u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 4u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 5u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 5u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 6u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 6u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 7u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 7u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx2];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 8u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 8u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 9u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 9u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 10u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 10u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 11u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 11u], a23);
                    }
                    {
                        const half4 u4 = layerCBDev[idx3];
                        a01 = fma(half2(u4.x, u4.x), tg_h01[c0 + 12u], a01);
                        a23 = fma(half2(u4.x, u4.x), tg_h23[c0 + 12u], a23);
                        a01 = fma(half2(u4.y, u4.y), tg_h01[c0 + 13u], a01);
                        a23 = fma(half2(u4.y, u4.y), tg_h23[c0 + 13u], a23);
                        a01 = fma(half2(u4.z, u4.z), tg_h01[c0 + 14u], a01);
                        a23 = fma(half2(u4.z, u4.z), tg_h23[c0 + 14u], a23);
                        a01 = fma(half2(u4.w, u4.w), tg_h01[c0 + 15u], a01);
                        a23 = fma(half2(u4.w, u4.w), tg_h23[c0 + 15u], a23);
                    }
                    const float2 f01 = float2(a01);
                    const float2 f23 = float2(a23);
                    acc = fma(float4(f01.x, f01.y, f23.x, f23.y), float4(sc), acc);
                }
            }
            acc.x += simd_shuffle_xor(acc.x, 8u); acc.y += simd_shuffle_xor(acc.y, 8u);
            acc.z += simd_shuffle_xor(acc.z, 8u); acc.w += simd_shuffle_xor(acc.w, 8u);
            acc.x += simd_shuffle_xor(acc.x, 4u); acc.y += simd_shuffle_xor(acc.y, 4u);
            acc.z += simd_shuffle_xor(acc.z, 4u); acc.w += simd_shuffle_xor(acc.w, 4u);
            acc.x += simd_shuffle_xor(acc.x, 2u); acc.y += simd_shuffle_xor(acc.y, 2u);
            acc.z += simd_shuffle_xor(acc.z, 2u); acc.w += simd_shuffle_xor(acc.w, 2u);
            acc.x += simd_shuffle_xor(acc.x, 1u); acc.y += simd_shuffle_xor(acc.y, 1u);
            acc.z += simd_shuffle_xor(acc.z, 1u); acc.w += simd_shuffle_xor(acc.w, 1u);
            if (inRow == 0u && r < 768u) {
                device const ushort* outPtr = (device const ushort*)(slice + 544768u + r * 8u);
                if (outPtr[0] < 1024u) {
                    const float d0 = float(as_type<half>(outPtr[1]));
                    const uint oc = outPtr[0];
                    acc.x += d0 * float(tg_h01[oc].x);
                    acc.y += d0 * float(tg_h01[oc].y);
                    acc.z += d0 * float(tg_h23[oc].x);
                    if (cnt > 3u) acc.w += d0 * float(tg_h23[oc].y);
                }
                if (outPtr[2] < 1024u) {
                    const float d1 = float(as_type<half>(outPtr[3]));
                    const uint oc = outPtr[2];
                    acc.x += d1 * float(tg_h01[oc].x);
                    acc.y += d1 * float(tg_h01[oc].y);
                    acc.z += d1 * float(tg_h23[oc].x);
                    if (cnt > 3u) acc.w += d1 * float(tg_h23[oc].y);
                }
                const float gain = float(*(device const half*)(slice + 552960u + r * 2u));
                acc *= gain;
                pairLatentOut[ulong(p0) * 768ul + ulong(r)] = acc.x * effectiveWts[p0];
                pairLatentOut[ulong(p1) * 768ul + ulong(r)] = acc.y * effectiveWts[p1];
                pairLatentOut[ulong(p2) * 768ul + ulong(r)] = acc.z * effectiveWts[p2];
                if (cnt > 3u) pairLatentOut[ulong(p3) * 768ul + ulong(r)] = acc.w * effectiveWts[p3];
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

    kernel void v2_moe_radix_bucket_512_ranked(
        device const ushort*                 top10IDs        [[buffer(0)]], // [M * 10]
        device const float*                  top10Wts        [[buffer(1)]], // [M * 10]
        device const uchar*                  isPrimarySpine  [[buffer(2)]], // [M] (1 = spine, 0 = off-spine)
        device const V2ExpertSlotDescriptor* slotTable512    [[buffer(3)]], // [512]
        device uint*                         compactedPairs  [[buffer(4)]], // [M * 10] (`m * 10 + k`)
        device float*                        effectiveWts    [[buffer(5)]], // [M * 10]
        device V2ActiveExpertBucket*         activeBuckets   [[buffer(6)]], // [maxBuckets]
        device uint*                         outNumActive    [[buffer(7)]], // [2]: active count, error flags
        constant uint&                       batchM          [[buffer(8)]],
        constant uint&                       rankIndex       [[buffer(9)]],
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
        const uint ownedCount = (numAct > rankIndex)
            ? ((numAct + 3u - rankIndex) >> 2u) : 0u;
        if (tid == 0u) {
            outNumActive[0] = numAct;
            outNumActive[1] = atomic_load_explicit(&tg_error, memory_order_relaxed);
            outNumActive[2] = 16u;
            outNumActive[3] = ownedCount;
            outNumActive[4] = 1u;
            outNumActive[5] = 12u;
            outNumActive[6] = ownedCount;
            outNumActive[7] = 1u;
        }
        // Deterministic descending-count, ascending-expertID ordering so all
        // four ranks agree which buckets belong to which rank.  Each rank owns
        // sorted positions `dst % 4 == rankIndex`; its buckets compact to
        // `activeBuckets[dst >> 2]`.  Non-owned pairs have their effective
        // weights zeroed so the combine kernel skips stale pair outputs and the
        // existing AllReduce sums the four partial routed latents.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (myCount > 0u) {
            uint within = 0u;
            for (uint e = 0u; e < tid; ++e) {
                if (atomic_load_explicit(&tg_atomicCounts[e], memory_order_relaxed) == myCount) {
                    within += 1u;
                }
            }
            const uint dst = tg_countStart[myCount] + within;
            if ((dst & 3u) == rankIndex) {
                V2ActiveExpertBucket b;
                b.expertID        = ushort(tid);
                b.format          = myFormat;
                b.startOffset     = myOffset;
                b.count           = myCount;
                b.pad             = 0u;
                b.arenaByteOffset = slotTable512[tid].arenaByteOffset;
                activeBuckets[dst >> 2u] = b;
            } else {
                for (uint pi = 0u; pi < myCount; ++pi) {
                    effectiveWts[compactedPairs[myOffset + pi]] = 0.0f;
                }
            }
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
    """

    /// Generates the HOBBIT-2D32 Metal source specialized for Variant D/G/E layout.
    /// Only the HOBBIT slice offsets/index stride/codebook stride/extraction rules change;
    /// production M<=4 `c12`/`c4` kernels read the codebook from global device memory so
    /// Variant E's 4,096-centroid (32 KiB) codebook needs no threadgroup-SRAM allocation.
    public static func source(for variant: HobbitShaderVariant) -> String {
        let bits = variant.indexBits
        let packed = variant.packedBlockBytes
        let mask: UInt32 = (1 << UInt32(bits)) - 1
        var out = source
        // 1) Extraction helper: little-endian `bits`-bit index from packed block bytes.
        let oldHelper = """
    inline uint v2_extract_hobbit_10bit(device const ushort* u16Block5, uint g) {
        const uint b  = 10u * g;
        const uint w  = b >> 4u;
        const uint sh = b & 15u;
        const uint lo = uint(u16Block5[w]);
        const uint hi = uint(u16Block5[min(w + 1u, 4u)]);
        return ((lo | (hi << 16u)) >> sh) & 1023u;
    }
    """
        let newHelper = """
    inline uint v2_extract_hobbit_10bit(device const ushort* u16Block, uint g) {
        device const uchar* b = (device const uchar*)u16Block;
        const uint bit = \(bits)u * g;
        const uint by = bit >> 3u;
        const uint sh = bit & 7u;
        const uint lo = uint(b[by]);
        const uint mid = uint(b[by + 1u]);
        const uint hi = uint(b[by + 2u]);
        return ((lo | (mid << 8u) | (hi << 16u)) >> sh) & \(mask)u;
    }
    inline uint4 v2_unpack4_hobbit_bits(device const ushort* u16Block, uint half16) {
        device const uchar* b = (device const uchar*)u16Block;
        const uint startBit = half16 * 4u * \(bits)u;
        uint idx[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint bit = startBit + \(bits)u * j;
            const uint by = bit >> 3u;
            const uint sh = bit & 7u;
            const uint lo = uint(b[by]);
            const uint mid = uint(b[by + 1u]);
            const uint hi = uint(b[by + 2u]);
            idx[j] = ((lo | (mid << 8u) | (hi << 16u)) >> sh) & \(mask)u;
        }
        return uint4(idx[0], idx[1], idx[2], idx[3]);
    }
    """
        guard out.contains(oldHelper) else { fatalError("BimodalLatentMoEShaders source helper mismatch") }
        out = out.replacingOccurrences(of: oldHelper, with: newHelper)
        // 2) Slice offsets/strides.
        out = out.replacingOccurrences(of: "ulong(p.layerCodebookIndex) * 1024ul", with: "ulong(p.layerCodebookIndex) * \(variant.centroidCount)ul")
        // Single-pass offset substitution: sequential replacements would cascade when one
        // variant's new offset equals another field's Variant-D literal (e.g. G's w1ScalesOffset
        // 540672 equals D's w1OutliersOffset literal).
        let offsetMap: [String: String] = [
            "245760u": "\(variant.w2IndicesOffset)u",
            "491520u": "\(variant.w1ScalesOffset)u",
            "516096u": "\(variant.w2ScalesOffset)u",
            "540672u": "\(variant.w1OutliersOffset)u",
            "544768u": "\(variant.w2OutliersOffset)u",
            "550912u": "\(variant.w1GainsOffset)u",
            "552960u": "\(variant.w2GainsOffset)u",
        ]
        let offRx = try! NSRegularExpression(pattern: "(245760|491520|516096|540672|544768|550912|552960)u")
        let offNS = out as NSString
        let offMatches = offRx.matches(in: out, range: NSRange(location: 0, length: offNS.length))
        for m in offMatches.reversed() {
            let key = offNS.substring(with: m.range)
            if let rep = offsetMap[key] {
                out = (out as NSString).replacingCharacters(in: m.range, with: rep)
            }
        }
        // 3) Index stride on lines that address a HOBBIT slice.
        out = out.split(separator: "\n", omittingEmptySubsequences: false).map { line -> String in
            var l = String(line)
            if l.contains("slice") && l.contains("* 10u") {
                l = l.replacingOccurrences(of: "* 10u", with: "* \(packed)u")
            }
            return l
        }.joined(separator: "\n")
        // 4) Manual 5-ushort 4-index unpack blocks -> generic helper (all c12/c4/half kernels).
        let pattern = #"const ushort w0 = u\[0\], w1 = u\[1\], w2 = u\[2\], w3 = u\[3\], w4 = u\[4\];\n\s*const ulong lo = ulong\(w0\) \| \(ulong\(w1\) << 16u\) \| \(ulong\(w2\) << 32u\) \| \(ulong\(w3\) << 48u\);\n\s*const ulong word = \(half16 == 0u\) \? lo : \(\(lo >> 40u\) \| \(ulong\(w4\) << 24u\)\);\n\s*const uint idx0 = uint\(word & 1023u\);\n\s*const uint idx1 = uint\(\(word >> 10u\) & 1023u\);\n\s*const uint idx2 = uint\(\(word >> 20u\) & 1023u\);\n\s*const uint idx3 = uint\(\(word >> 30u\) & 1023u\);"#
        let repl = """
                    const uint4 idx4 = v2_unpack4_hobbit_bits(u, half16);
                    const uint idx0 = idx4.x;
                    const uint idx1 = idx4.y;
                    const uint idx2 = idx4.z;
                    const uint idx3 = idx4.w;
                    """
        guard let regex = try? NSRegularExpression(pattern: pattern) else { fatalError("regex") }
        let ns = out as NSString
        let matches = regex.matches(in: out, range: NSRange(location: 0, length: ns.length))
        guard matches.count == 12 else {
            fatalError("expected 12 c12/c4 unpack blocks for variant source, matched \(matches.count)")
        }
        out = regex.stringByReplacingMatches(in: out, range: NSRange(location: 0, length: (out as NSString).length), withTemplate: NSRegularExpression.escapedTemplate(for: repl))
        // 5) Variant G/E codebooks (16/32 KiB) exceed the 8 KiB `tg_cb[1024]` SRAM copies:
        //    read the active centroid table directly from global device memory in the legacy
        //    BK32/coalesced/fast HOBBIT kernels as well (M<=4 c12/c4 kernels already do).
        let scopedCB = #"if \(bucket\.format == 2u\) \{\s*device const half4\* layerCB = allCodebooks \+ ulong\(p\.layerCodebookIndex\) \* \d+ul;\s*for \(uint i = tid; i < 1024u; i \+= 128u\) \{\s*tg_cb\[i\] = layerCB\[i\];\s*\}\s*threadgroup_barrier\(mem_flags::mem_threadgroup\);\s*\}"#
        guard let scopedRx = try? NSRegularExpression(pattern: scopedCB) else { fatalError("scopedCB regex") }
        let scopedMatches = scopedRx.numberOfMatches(in: out, range: NSRange(location: 0, length: (out as NSString).length))
        guard scopedMatches == 2 else {
            fatalError("expected 2 scoped tg_cb blocks, got \(scopedMatches)")
        }
        out = scopedRx.stringByReplacingMatches(
            in: out,
            range: NSRange(location: 0, length: (out as NSString).length),
            withTemplate: "device const half4* layerCBDev = allCodebooks + ulong(p.layerCodebookIndex) * \(variant.centroidCount)ul;"
        )
        let copyLoop = #"for \(uint i = tid; i < 1024u; i \+= 128u\) \{\s*tg_cb3?2?\[i\] = layerCBDev\[i\];\s*\}"#
        guard let copyRx = try? NSRegularExpression(pattern: copyLoop) else { fatalError("copyLoop regex") }
        let copyMatches = copyRx.numberOfMatches(in: out, range: NSRange(location: 0, length: (out as NSString).length))
        guard copyMatches == 8 else {
            fatalError("expected 8 tg_cb copy loops, got \(copyMatches)")
        }
        out = copyRx.stringByReplacingMatches(
            in: out,
            range: NSRange(location: 0, length: (out as NSString).length),
            withTemplate: "// variant \(variant.indexBits)-bit: global codebook reads (no 8 KiB SRAM copy)"
        )
        out = out.replacingOccurrences(of: "float4(tg_cb[", with: "float4(layerCBDev[")
        out = out.replacingOccurrences(of: "float4(tg_cb32[", with: "float4(layerCBDev[")
        guard !out.contains("float4(tg_cb[") && !out.contains("float4(tg_cb32[") else {
            fatalError("residual tg_cb codebook access in variant source")
        }
        return out
    }
}

/// Precompiled compute pipeline state bundle for `V2-M2.2` Radix-Bucket + Bimodal Latent-MoE kernels.
public final class BimodalLatentMoEPipelines: @unchecked Sendable {
    public let radixBucket512PSO: MTLComputePipelineState
    public let rankedRadixBucket512PSO: MTLComputePipelineState
    public let rankCompact512PSO: MTLComputePipelineState
    public let rankCompact512BalancedPSO: MTLComputePipelineState
    public let decodeHobbitReferenceTestPSO: MTLComputePipelineState
    public let w1SqReLUPSO: MTLComputePipelineState
    public let w2PerPairPSO: MTLComputePipelineState
    public let w1MXFP4OnlyPSO: MTLComputePipelineState
    public let w1HobbitOnlyPSO: MTLComputePipelineState
    public let w2MXFP4OnlyPSO: MTLComputePipelineState
    public let w2HobbitOnlyPSO: MTLComputePipelineState
    public let w1HobbitC12PSO: MTLComputePipelineState
    public let w2HobbitC12PSO: MTLComputePipelineState
    public let w1HobbitC4PSO: MTLComputePipelineState
    public let w2HobbitC4PSO: MTLComputePipelineState
    public let w1HobbitC4HalfPSO: MTLComputePipelineState
    public let w2HobbitC4HalfPSO: MTLComputePipelineState
    public let w1HobbitMixedHalfPSO: MTLComputePipelineState
    public let w2HobbitMixedHalfPSO: MTLComputePipelineState
    public let w1HobbitC12HalfPSO: MTLComputePipelineState
    public let w2HobbitC12HalfPSO: MTLComputePipelineState
    public let useHalfC12: Bool
    public let useHalfC4: Bool
    public let combineTop10PSO: MTLComputePipelineState

    // Locked Variant-D MTP Block-40 PSOs (used whenever `layerCodebookIndex == 28` under G/E).
    private let dW1HobbitOnlyPSO: MTLComputePipelineState
    private let dW2HobbitOnlyPSO: MTLComputePipelineState
    private let dW1HobbitC12PSO: MTLComputePipelineState
    private let dW2HobbitC12PSO: MTLComputePipelineState
    private let dW1HobbitC4PSO: MTLComputePipelineState
    private let dW2HobbitC4PSO: MTLComputePipelineState
    private let dW1HobbitC4HalfPSO: MTLComputePipelineState
    private let dW2HobbitC4HalfPSO: MTLComputePipelineState
    private let dW1HobbitMixedHalfPSO: MTLComputePipelineState
    private let dW2HobbitMixedHalfPSO: MTLComputePipelineState
    private let dW1HobbitC12HalfPSO: MTLComputePipelineState
    private let dW2HobbitC12HalfPSO: MTLComputePipelineState
    private let activeVariant: HobbitShaderVariant?
    private let mtpCodebookOffsetDelta: Int
    private let forceGeneralTargetPath: Bool
    private let useMxFP4FastM4: Bool
    private let useMxFP4FastM2: Bool
    private let useMxFP4SingleInitBarrier: Bool

    public init(
        shaderLibrary: V2ShaderLibrary,
        dShaderLibrary: V2ShaderLibrary? = nil,
        variant: HobbitShaderVariant? = nil,
        forceGeneralTargetPath: Bool = false
    ) throws {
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
        self.rankedRadixBucket512PSO = try makePSO("v2_moe_radix_bucket_512_ranked")
        self.rankCompact512PSO = try makePSO("v2_moe_rank_compact_512")
        self.rankCompact512BalancedPSO = try makePSO("v2_moe_rank_compact_512_balanced")
        self.decodeHobbitReferenceTestPSO = try makePSO("v2_decode_hobbit2d32_reference_test")
        let w1BK32 = try makePSO("v2_bimodal_moe_w1_sqrelu")
        let w2BK32 = try makePSO("v2_bimodal_moe_w2_per_pair")
        let w1Coal = try makePSO("v2_bimodal_moe_w1_sqrelu_coalesced")
        let w2Coal = try makePSO("v2_bimodal_moe_w2_per_pair_coalesced")
        self.w1SqReLUPSO = useCoalesced ? w1Coal : w1BK32
        self.w2PerPairPSO = useCoalesced ? w2Coal : w2BK32
        self.w1MXFP4OnlyPSO = try makePSO("v2_bimodal_moe_w1_mxfp4_fast")
        self.w1HobbitOnlyPSO = try makePSO("v2_bimodal_moe_w1_hobbit_fast")
        self.w2MXFP4OnlyPSO = try makePSO("v2_bimodal_moe_w2_mxfp4_fast")
        self.w2HobbitOnlyPSO = try makePSO("v2_bimodal_moe_w2_hobbit_fast")
        self.w1HobbitC12PSO = try makePSO("v2_bimodal_moe_w1_hobbit_c12")
        self.w2HobbitC12PSO = try makePSO("v2_bimodal_moe_w2_hobbit_c12")
        self.w1HobbitC4PSO = try makePSO("v2_bimodal_moe_w1_hobbit_c4")
        self.w2HobbitC4PSO = try makePSO("v2_bimodal_moe_w2_hobbit_c4")
        self.w1HobbitC4HalfPSO = try makePSO("v2_bimodal_moe_w1_hobbit_c4_half")
        self.w2HobbitC4HalfPSO = try makePSO("v2_bimodal_moe_w2_hobbit_c4_half")
        self.w1HobbitMixedHalfPSO = try makePSO("v2_bimodal_moe_w1_hobbit_mixed_half")
        self.w2HobbitMixedHalfPSO = try makePSO("v2_bimodal_moe_w2_hobbit_mixed_half")
        self.w1HobbitC12HalfPSO = try makePSO("v2_bimodal_moe_w1_hobbit_c12_half")
        self.w2HobbitC12HalfPSO = try makePSO("v2_bimodal_moe_w2_hobbit_c12_half")
        self.useHalfC12 = ProcessInfo.processInfo.environment["TTDD_V2_MOE_C12_HALF"] == "1"
        self.useHalfC4 = ProcessInfo.processInfo.environment["TTDD_V2_MOE_C4_HALF"] == "1"
        self.combineTop10PSO = try makePSO("v2_moe_combine_top10")
        self.activeVariant = variant
        self.forceGeneralTargetPath = forceGeneralTargetPath
        self.useMxFP4FastM4 = ProcessInfo.processInfo.environment["TTDD_V3_MOE_MXFP4_FAST_M4"] == "1"
        self.useMxFP4FastM2 = ProcessInfo.processInfo.environment["TTDD_V3_MOE_MXFP4_FAST_M2"] != "0"
        self.useMxFP4SingleInitBarrier = ProcessInfo.processInfo.environment["TTDD_V3_MXFP4_SINGLE_INIT_BARRIER"] != "0"
        if let variant, variant.centroidCount != 1024 {
            self.mtpCodebookOffsetDelta = 28 * (variant.centroidCount * 8 - 1024 * 8)
        } else {
            self.mtpCodebookOffsetDelta = 0
        }
        if let dLib = dShaderLibrary?.library {
            func makeDPSO(_ name: String) throws -> MTLComputePipelineState {
                guard let fn = dLib.makeFunction(name: name) else {
                    throw NSError(
                        domain: "BimodalLatentMoEPipelines",
                        code: 1,
                        userInfo: [NSLocalizedDescriptionKey: "missing D Metal function \(name)"]
                    )
                }
                return try shaderLibrary.device.makeComputePipelineState(function: fn)
            }
            self.dW1HobbitOnlyPSO = try makeDPSO("v2_bimodal_moe_w1_hobbit_fast")
            self.dW2HobbitOnlyPSO = try makeDPSO("v2_bimodal_moe_w2_hobbit_fast")
            self.dW1HobbitC12PSO = try makeDPSO("v2_bimodal_moe_w1_hobbit_c12")
            self.dW2HobbitC12PSO = try makeDPSO("v2_bimodal_moe_w2_hobbit_c12")
            self.dW1HobbitC4PSO = try makeDPSO("v2_bimodal_moe_w1_hobbit_c4")
            self.dW2HobbitC4PSO = try makeDPSO("v2_bimodal_moe_w2_hobbit_c4")
            self.dW1HobbitC4HalfPSO = try makeDPSO("v2_bimodal_moe_w1_hobbit_c4_half")
            self.dW2HobbitC4HalfPSO = try makeDPSO("v2_bimodal_moe_w2_hobbit_c4_half")
            self.dW1HobbitMixedHalfPSO = try makeDPSO("v2_bimodal_moe_w1_hobbit_mixed_half")
            self.dW2HobbitMixedHalfPSO = try makeDPSO("v2_bimodal_moe_w2_hobbit_mixed_half")
            self.dW1HobbitC12HalfPSO = try makeDPSO("v2_bimodal_moe_w1_hobbit_c12_half")
            self.dW2HobbitC12HalfPSO = try makeDPSO("v2_bimodal_moe_w2_hobbit_c12_half")
        } else {
            self.dW1HobbitOnlyPSO = self.w1HobbitOnlyPSO
            self.dW2HobbitOnlyPSO = self.w2HobbitOnlyPSO
            self.dW1HobbitC12PSO = self.w1HobbitC12PSO
            self.dW2HobbitC12PSO = self.w2HobbitC12PSO
            self.dW1HobbitC4PSO = self.w1HobbitC4PSO
            self.dW2HobbitC4PSO = self.w2HobbitC4PSO
            self.dW1HobbitC4HalfPSO = self.w1HobbitC4HalfPSO
            self.dW2HobbitC4HalfPSO = self.w2HobbitC4HalfPSO
            self.dW1HobbitMixedHalfPSO = self.w1HobbitMixedHalfPSO
            self.dW2HobbitMixedHalfPSO = self.w2HobbitMixedHalfPSO
            self.dW1HobbitC12HalfPSO = self.w1HobbitC12HalfPSO
            self.dW2HobbitC12HalfPSO = self.w2HobbitC12HalfPSO
        }
    }

    @inline(__always)
    private func isMTPLayer(_ layerIndex: UInt32) -> Bool {
        layerIndex == UInt32(28)
    }

    @inline(__always)
    private func effectiveCodebookOffset(layerIndex: UInt32, offset: Int) -> Int {
        if isMTPLayer(layerIndex) && mtpCodebookOffsetDelta != 0 {
            return offset + mtpCodebookOffsetDelta
        }
        return offset
    }

    /// Encodes high-occupancy split `MXFP4` (`<= 8 KiB` SRAM = `4` TGs/core = `2.0x` M2 warps!) + `HOBBIT-2D32` (`2` TGs/core)
    /// `W1` & `W2` using the existing `radixBucket512PSO` indirect-dispatch buffer (`indirectBufferOffset` = `w1` & `w2`).
    public func encodeSplitRoutedW1W2Indirect(
        encoder: MTLComputeCommandEncoder,
        expertArenaBuf: MTLBuffer,
        codebooksBuf: MTLBuffer, codebooksOffset: Int,
        zLatentBuf: MTLBuffer, zLatentOffset: Int,
        activeBucketsBuf: MTLBuffer, activeBucketsOffset: Int,
        compactedPairsBuf: MTLBuffer, compactedPairsOffset: Int,
        effectiveWeightsBuf: MTLBuffer, effectiveWeightsOffset: Int,
        intermBuf: MTLBuffer, intermOffset: Int,
        pairLatentOutBuf: MTLBuffer, pairLatentOutOffset: Int,
        indirectArgsBuf: MTLBuffer, w1IndirectOffset: Int, w2IndirectOffset: Int,
        params: BimodalLatentMoEShaders.MoEDispatchParams
    ) {
        var dp = params
        if !useMxFP4SingleInitBarrier { dp.flags |= 1 }
        let tg = MTLSize(width: 128, height: 1, depth: 1)
        let mtp = isMTPLayer(params.layerCodebookIndex)
        let cbOffset = effectiveCodebookOffset(layerIndex: params.layerCodebookIndex, offset: codebooksOffset)

        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(zLatentBuf, offset: zLatentOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 5)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
        // Single coalesced dispatch handles BOTH MXFP4 and HOBBIT buckets (branch is per-bucket) and
        // mixes `count <= 2` scalar-dot + `count >= 3` MMA paths, instead of launching two
        // full indirect grids where half the threadgroups early-return on format mismatch.
        // Exact all-MXFP4 target layers have no HOBBIT buckets: skip the dead
        // HOBBIT c12 indirect dispatch (56 early-return dispatches/token saved).
        if !(forceGeneralTargetPath && !mtp) {
            encoder.setComputePipelineState(mtp ? dW1HobbitC12PSO : (useHalfC12 ? w1HobbitC12HalfPSO : w1HobbitC12PSO))
            encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w1IndirectOffset, threadsPerThreadgroup: tg)
        }
        let exactMXFP4Fast = forceGeneralTargetPath && !mtp &&
            (params.batchM == 1 || (params.batchM == 2 && useMxFP4FastM2) || (params.batchM <= 4 && useMxFP4FastM4))
        encoder.setComputePipelineState(exactMXFP4Fast ? w1MXFP4OnlyPSO : w1SqReLUPSO)
        encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w1IndirectOffset, threadsPerThreadgroup: tg)

        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(effectiveWeightsBuf, offset: effectiveWeightsOffset, index: 5)
        encoder.setBuffer(pairLatentOutBuf, offset: pairLatentOutOffset, index: 6)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
        if !(forceGeneralTargetPath && !mtp) {
            encoder.setComputePipelineState(mtp ? dW2HobbitC12PSO : (useHalfC12 ? w2HobbitC12HalfPSO : w2HobbitC12PSO))
            encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w2IndirectOffset, threadsPerThreadgroup: tg)
        }
        encoder.setComputePipelineState(exactMXFP4Fast ? w2MXFP4OnlyPSO : w2PerPairPSO)
        encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w2IndirectOffset, threadsPerThreadgroup: tg)
    }

    /// M<=4 HOBBIT-only indirect dispatch: `count <= 2` uses the existing
    /// c12 float kernel and `count 3..4` uses the new FP32 scalar c4 kernel.
    public func encodeSplitRoutedHobbitMixedIndirect(
        encoder: MTLComputeCommandEncoder,
        expertArenaBuf: MTLBuffer,
        codebooksBuf: MTLBuffer, codebooksOffset: Int,
        zLatentBuf: MTLBuffer, zLatentOffset: Int,
        activeBucketsBuf: MTLBuffer, activeBucketsOffset: Int,
        compactedPairsBuf: MTLBuffer, compactedPairsOffset: Int,
        effectiveWeightsBuf: MTLBuffer, effectiveWeightsOffset: Int,
        intermBuf: MTLBuffer, intermOffset: Int,
        pairLatentOutBuf: MTLBuffer, pairLatentOutOffset: Int,
        indirectArgsBuf: MTLBuffer, w1IndirectOffset: Int, w2IndirectOffset: Int,
        params: BimodalLatentMoEShaders.MoEDispatchParams
    ) {
        var dp = params
        if !useMxFP4SingleInitBarrier { dp.flags |= 1 }
        let tg = MTLSize(width: 128, height: 1, depth: 1)
        let mtp = isMTPLayer(params.layerCodebookIndex)
        let cbOffset = effectiveCodebookOffset(layerIndex: params.layerCodebookIndex, offset: codebooksOffset)
        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(zLatentBuf, offset: zLatentOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 5)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
        encoder.setComputePipelineState(mtp ? dW1HobbitC4HalfPSO : w1HobbitC4HalfPSO)
        encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w1IndirectOffset, threadsPerThreadgroup: tg)

        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(effectiveWeightsBuf, offset: effectiveWeightsOffset, index: 5)
        encoder.setBuffer(pairLatentOutBuf, offset: pairLatentOutOffset, index: 6)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
        encoder.setComputePipelineState(mtp ? dW2HobbitC4HalfPSO : w2HobbitC4HalfPSO)
        encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w2IndirectOffset, threadsPerThreadgroup: tg)
    }

    public func encodeSplitRoutedHobbitC4Indirect(
        encoder: MTLComputeCommandEncoder,
        expertArenaBuf: MTLBuffer,
        codebooksBuf: MTLBuffer, codebooksOffset: Int,
        zLatentBuf: MTLBuffer, zLatentOffset: Int,
        activeBucketsBuf: MTLBuffer, activeBucketsOffset: Int,
        compactedPairsBuf: MTLBuffer, compactedPairsOffset: Int,
        effectiveWeightsBuf: MTLBuffer, effectiveWeightsOffset: Int,
        intermBuf: MTLBuffer, intermOffset: Int,
        pairLatentOutBuf: MTLBuffer, pairLatentOutOffset: Int,
        indirectArgsBuf: MTLBuffer, w1IndirectOffset: Int, w2IndirectOffset: Int,
        params: BimodalLatentMoEShaders.MoEDispatchParams,
        ownedKind: Int = -1
    ) {
        var dp = params
        if !useMxFP4SingleInitBarrier { dp.flags |= 1 }
        let tg = MTLSize(width: 128, height: 1, depth: 1)
        let mtp = isMTPLayer(params.layerCodebookIndex)
        let cbOffset = effectiveCodebookOffset(layerIndex: params.layerCodebookIndex, offset: codebooksOffset)
        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(zLatentBuf, offset: zLatentOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 5)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
        if ownedKind != 0 {
            encoder.setComputePipelineState(mtp ? dW1HobbitC12PSO : (useHalfC12 ? w1HobbitC12HalfPSO : w1HobbitC12PSO))
            encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w1IndirectOffset, threadsPerThreadgroup: tg)
        }
        if ownedKind != 1 {
            encoder.setComputePipelineState(mtp ? dW1HobbitC4PSO : (useHalfC4 ? w1HobbitC4HalfPSO : w1HobbitC4PSO))
            encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w1IndirectOffset, threadsPerThreadgroup: tg)
        }

        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(effectiveWeightsBuf, offset: effectiveWeightsOffset, index: 5)
        encoder.setBuffer(pairLatentOutBuf, offset: pairLatentOutOffset, index: 6)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
        if ownedKind != 0 {
            encoder.setComputePipelineState(mtp ? dW2HobbitC12PSO : (useHalfC12 ? w2HobbitC12HalfPSO : w2HobbitC12PSO))
            encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w2IndirectOffset, threadsPerThreadgroup: tg)
        }
        if ownedKind != 1 {
            encoder.setComputePipelineState(mtp ? dW2HobbitC4PSO : (useHalfC4 ? w2HobbitC4HalfPSO : w2HobbitC4PSO))
            encoder.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: w2IndirectOffset, threadsPerThreadgroup: tg)
        }
    }

    /// Auto-selects the HOBBIT `c12+c4` path for `batchM <= 4` (MTP draft hops,
    /// where all pinned MTP experts are HOBBIT format 2) and the general
    /// `c12+MMA` path otherwise.
    public func encodeSplitRoutedW1W2IndirectAuto(
        encoder: MTLComputeCommandEncoder,
        expertArenaBuf: MTLBuffer,
        codebooksBuf: MTLBuffer, codebooksOffset: Int,
        zLatentBuf: MTLBuffer, zLatentOffset: Int,
        activeBucketsBuf: MTLBuffer, activeBucketsOffset: Int,
        compactedPairsBuf: MTLBuffer, compactedPairsOffset: Int,
        effectiveWeightsBuf: MTLBuffer, effectiveWeightsOffset: Int,
        intermBuf: MTLBuffer, intermOffset: Int,
        pairLatentOutBuf: MTLBuffer, pairLatentOutOffset: Int,
        indirectArgsBuf: MTLBuffer, w1IndirectOffset: Int, w2IndirectOffset: Int,
        params: BimodalLatentMoEShaders.MoEDispatchParams,
        ownedKind: Int = -1
    ) {
        // Exact all-MXFP4 target layers need the general coalesced MXFP4 kernels even
        // at M<=4; the HOBBIT-only c12/c4 path is only for HOBBIT target layers and
        // MTP Block-40 (layerCodebookIndex == 28, always Variant-D HOBBIT).
        if params.batchM <= 4 && !(forceGeneralTargetPath && params.layerCodebookIndex != 28) {
            encodeSplitRoutedHobbitC4Indirect(
                encoder: encoder,
                expertArenaBuf: expertArenaBuf,
                codebooksBuf: codebooksBuf, codebooksOffset: codebooksOffset,
                zLatentBuf: zLatentBuf, zLatentOffset: zLatentOffset,
                activeBucketsBuf: activeBucketsBuf, activeBucketsOffset: activeBucketsOffset,
                compactedPairsBuf: compactedPairsBuf, compactedPairsOffset: compactedPairsOffset,
                effectiveWeightsBuf: effectiveWeightsBuf, effectiveWeightsOffset: effectiveWeightsOffset,
                intermBuf: intermBuf, intermOffset: intermOffset,
                pairLatentOutBuf: pairLatentOutBuf, pairLatentOutOffset: pairLatentOutOffset,
                indirectArgsBuf: indirectArgsBuf,
                w1IndirectOffset: w1IndirectOffset, w2IndirectOffset: w2IndirectOffset,
                params: params,
                ownedKind: ownedKind
            )
        } else {
            encodeSplitRoutedW1W2Indirect(
                encoder: encoder,
                expertArenaBuf: expertArenaBuf,
                codebooksBuf: codebooksBuf, codebooksOffset: codebooksOffset,
                zLatentBuf: zLatentBuf, zLatentOffset: zLatentOffset,
                activeBucketsBuf: activeBucketsBuf, activeBucketsOffset: activeBucketsOffset,
                compactedPairsBuf: compactedPairsBuf, compactedPairsOffset: compactedPairsOffset,
                effectiveWeightsBuf: effectiveWeightsBuf, effectiveWeightsOffset: effectiveWeightsOffset,
                intermBuf: intermBuf, intermOffset: intermOffset,
                pairLatentOutBuf: pairLatentOutBuf, pairLatentOutOffset: pairLatentOutOffset,
                indirectArgsBuf: indirectArgsBuf,
                w1IndirectOffset: w1IndirectOffset, w2IndirectOffset: w2IndirectOffset,
                params: params
            )
        }
    }

    /// Direct-grid variant of `encodeSplitRoutedW1W2Indirect` for explicit `(16, numActive, 1)` / `(12, numActive, 1)` dispatches.
    public func encodeSplitRoutedW1W2Direct(
        encoder: MTLComputeCommandEncoder,
        expertArenaBuf: MTLBuffer,
        codebooksBuf: MTLBuffer, codebooksOffset: Int,
        zLatentBuf: MTLBuffer, zLatentOffset: Int,
        activeBucketsBuf: MTLBuffer, activeBucketsOffset: Int,
        compactedPairsBuf: MTLBuffer, compactedPairsOffset: Int,
        effectiveWeightsBuf: MTLBuffer, effectiveWeightsOffset: Int,
        intermBuf: MTLBuffer, intermOffset: Int,
        pairLatentOutBuf: MTLBuffer, pairLatentOutOffset: Int,
        numActive: Int,
        params: BimodalLatentMoEShaders.MoEDispatchParams
    ) {
        guard numActive > 0 else { return }
        var dp = params
        if !useMxFP4SingleInitBarrier { dp.flags |= 1 }
        let tg = MTLSize(width: 128, height: 1, depth: 1)
        let mtp = isMTPLayer(params.layerCodebookIndex)
        let cbOffset = effectiveCodebookOffset(layerIndex: params.layerCodebookIndex, offset: codebooksOffset)
        let gW1 = MTLSize(width: 16, height: numActive, depth: 1)
        let gW2 = MTLSize(width: 12, height: numActive, depth: 1)

        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(zLatentBuf, offset: zLatentOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 5)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
        encoder.setComputePipelineState(w1MXFP4OnlyPSO)
        encoder.dispatchThreadgroups(gW1, threadsPerThreadgroup: tg)
        encoder.setComputePipelineState(mtp ? dW1HobbitOnlyPSO : w1HobbitOnlyPSO)
        encoder.dispatchThreadgroups(gW1, threadsPerThreadgroup: tg)

        encoder.setBuffer(expertArenaBuf, offset: 0, index: 0)
        encoder.setBuffer(codebooksBuf, offset: cbOffset, index: 1)
        encoder.setBuffer(intermBuf, offset: intermOffset, index: 2)
        encoder.setBuffer(activeBucketsBuf, offset: activeBucketsOffset, index: 3)
        encoder.setBuffer(compactedPairsBuf, offset: compactedPairsOffset, index: 4)
        encoder.setBuffer(effectiveWeightsBuf, offset: effectiveWeightsOffset, index: 5)
        encoder.setBuffer(pairLatentOutBuf, offset: pairLatentOutOffset, index: 6)
        encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
        encoder.setComputePipelineState(w2MXFP4OnlyPSO)
        encoder.dispatchThreadgroups(gW2, threadsPerThreadgroup: tg)
        encoder.setComputePipelineState(mtp ? dW2HobbitOnlyPSO : w2HobbitOnlyPSO)
        encoder.dispatchThreadgroups(gW2, threadsPerThreadgroup: tg)
    }
}
