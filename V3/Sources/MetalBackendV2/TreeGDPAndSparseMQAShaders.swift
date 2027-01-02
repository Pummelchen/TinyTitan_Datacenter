import Foundation
import Metal

/// Ancestor-Indexed `4`-Tap Causal `conv1d` + Single-Load `16.0 KiB` In-SRAM `[128 x 64]` `Tree-GDP`
/// + Per-Session Unioned Top-`2048` Replicated `q8Group64` NoPE Sparse MQA Metal 3.1 Kernels (`V2-M2.3`).
///
/// Key Mistral 5 Nano (`NemoChonk`) Mathematical Laws Enforced Here:
/// 1. **NO RoPE (`dsa.ropeHeadDim == 0`):** Zero positional rotation on Sparse MQA `Q`/`K` or DSA Indexer `Q`/`K`.
/// 2. **Zero Sibling Leakage in `conv1d` and `GDP`:** Every speculative tree node `v in 0..<V` reads its exact
///    3 ancestor taps `anc1[v], anc2[v], anc3[v]` (`>= 0` in-step ancestor node, `-1/-2/-3` committed history)
///    and rolls out `S[128, 64]` from its exact parent's post-Householder state (`16.0 KiB` `tg_checkpoint` SRAM
///    or parent scratch slot), never sequentially across lateral branches `[d1a, d1b]`.
/// 3. **Exact `GDP` Decay & L2 Norms:** `q` uses `rsqrt(sum(q^2)+1e-6)*rsqrt(128)`, `k` uses `rsqrt(sum(k^2)+1e-6)`
///    (NO `rsqrt(128)` on `k`!), `decay[0] = exp(-exp(A_log) * softplus(d + dt_bias))`, **`decay[1] = 1`, `decay[2] = 1`**,
///    and output `o_norm[384]` is indexed `head * 64 + j`.
public enum TreeGDPAndSparseMQAShaders {
    /// Per-tree-node descriptor (`V <= 6` nodes per session).
    public struct TreeNodeSpec: Equatable, Sendable {
        public var parentNode: Int16  // -1 for root `v = 0` (`t0`), else `0..<(v)`
        public var anc1: Int16        // t-1 tap: >=0 tree node index, -1 newest history slot 2, -2 slot 1, -3 slot 0
        public var anc2: Int16        // t-2 tap
        public var anc3: Int16        // t-3 tap
        public var dstGDPSlot: Int32  // full-model GDP slot index (0..<57); for `v = 0` equals session spine slot!
        public var srcGDPSlot: Int32  // full-model GDP slot index of parent (used if parent != cached SRAM checkpoint)

        public init(
            parentNode: Int16,
            anc1: Int16,
            anc2: Int16,
            anc3: Int16,
            dstGDPSlot: Int32,
            srcGDPSlot: Int32
        ) {
            self.parentNode = parentNode
            self.anc1 = anc1
            self.anc2 = anc2
            self.anc3 = anc3
            self.dstGDPSlot = dstGDPSlot
            self.srcGDPSlot = srcGDPSlot
        }
    }

    public struct GDPConvParams: Sendable {
        public var sessionsS: UInt32
        public var treeWidthV: UInt32
        public var channelsC: UInt32       // 768 (q), 2304 (k), or 1152 (v)
        public var histChannelOffset: UInt32 // 0 (q), 768 (k), or 3072 (v) within the 4224-channel 3-tap history
        public var gdpBlockOrdinal: UInt32 // 0..<32
        public var commitSpineHistory: UInt32 // 1 = leave history untouched during step (committed on accept), 0 = test

        public init(
            sessionsS: Int,
            treeWidthV: Int,
            channelsC: Int,
            histChannelOffset: Int,
            gdpBlockOrdinal: Int,
            commitSpineHistory: Bool = false
        ) {
            self.sessionsS = UInt32(sessionsS)
            self.treeWidthV = UInt32(treeWidthV)
            self.channelsC = UInt32(channelsC)
            self.histChannelOffset = UInt32(histChannelOffset)
            self.gdpBlockOrdinal = UInt32(gdpBlockOrdinal)
            self.commitSpineHistory = commitSpineHistory ? 1 : 0
        }
    }

    public struct GDPFusedQKVConvParams: Sendable {
        public var sessionsS: UInt32
        public var treeWidthV: UInt32
        public var gdpBlockOrdinal: UInt32
        public var linearChainOnlyTerminalHistory: UInt32

        public init(
            sessionsS: Int,
            treeWidthV: Int,
            gdpBlockOrdinal: Int,
            linearChainOnlyTerminalHistory: Bool = false
        ) {
            self.sessionsS = UInt32(sessionsS)
            self.treeWidthV = UInt32(treeWidthV)
            self.gdpBlockOrdinal = UInt32(gdpBlockOrdinal)
            self.linearChainOnlyTerminalHistory = linearChainOnlyTerminalHistory ? 1 : 0
        }
    }

    public struct GDPTreeRolloutParams: Sendable {
        public var sessionsS: UInt32
        public var treeWidthV: UInt32
        public var gdpBlockOrdinal: UInt32 // 0..<32
        public var secondCheckpointNode: Int32 // e.g. `1` (`d1a`) in V=6 when `d1a` has >=2 children, else `-1`

        public init(
            sessionsS: Int,
            treeWidthV: Int,
            gdpBlockOrdinal: Int,
            secondCheckpointNode: Int = -1
        ) {
            self.sessionsS = UInt32(sessionsS)
            self.treeWidthV = UInt32(treeWidthV)
            self.gdpBlockOrdinal = UInt32(gdpBlockOrdinal)
            self.secondCheckpointNode = Int32(secondCheckpointNode)
        }
    }

    public struct SparseMQAParams: Sendable {
        public var sessionsS: UInt32
        public var treeWidthV: UInt32
        public var prefixSelectedCount: UInt32 // U <= 2304 unioned prefix tokens
        public var splitKChunks: UInt32        // e.g. 16 -> 16 * 4 = 64 simdgroups per session!
        public var scale: Float                // 0.0625f = 1 / sqrt(256)

        public init(
            sessionsS: Int,
            treeWidthV: Int,
            prefixSelectedCount: Int,
            splitKChunks: Int = 16,
            scale: Float = 0.0625
        ) {
            self.sessionsS = UInt32(sessionsS)
            self.treeWidthV = UInt32(treeWidthV)
            self.prefixSelectedCount = UInt32(prefixSelectedCount)
            self.splitKChunks = UInt32(max(1, min(16, splitKChunks)))
            self.scale = scale
        }
    }

    public static let source: String = """
    struct V2TreeNodeSpec {
        short parentNode;
        short anc1;
        short anc2;
        short anc3;
        int   dstGDPSlot;
        int   srcGDPSlot;
    };

    struct V2GDPConvParams {
        uint sessionsS;
        uint treeWidthV;
        uint channelsC;
        uint histChannelOffset;
        uint gdpBlockOrdinal;
        uint commitSpineHistory;
    };

    struct V2GDPFusedQKVConvParams {
        uint sessionsS;
        uint treeWidthV;
        uint gdpBlockOrdinal;
        uint linearChainOnlyTerminalHistory;
    };

    struct V2GDPTreeRolloutParams {
        uint sessionsS;
        uint treeWidthV;
        uint gdpBlockOrdinal;
        int  secondCheckpointNode;
    };

    struct V2SparseMQAParams {
        uint  sessionsS;
        uint  treeWidthV;
        uint  prefixSelectedCount;
        uint  splitKChunks;
        float scale;
    };

    constant ulong V2_GDP_BLOCK_USHORTS = 61824ul;
    constant ulong V2_GDP_SLOT_USHORTS  = 32ul * V2_GDP_BLOCK_USHORTS;
    constant ulong V2_GDP_HIST_OFFSET   = 49152ul;
    constant ulong V2_GDP_HIST_CHANNELS = 4224ul;

    inline float v2_gdp_bf16_weight(ulong packed, uint shift) {
        return v2_bf16_to_f32(ushort((packed >> shift) & 0xFFFFul));
    }

    inline ulong v2_gdp_pack_bf16x4(float4 x) {
        return ulong(v2_f32_to_bf16_rne(x.x))
            | (ulong(v2_f32_to_bf16_rne(x.y)) << 16ul)
            | (ulong(v2_f32_to_bf16_rne(x.z)) << 32ul)
            | (ulong(v2_f32_to_bf16_rne(x.w)) << 48ul);
    }

    inline void v2_gdp_conv1d_scalar(
        device const ushort* rawProjBF16,
        device const ushort* convWeight,
        device ushort* gdpPoolBF16,
        device const V2TreeNodeSpec* treeSpecs,
        device ushort* convOutBF16,
        uint treeWidthV, uint channelsC, uint histChannelOffset, uint gdpBlockOrdinal,
        uint s, uint v, uint c
    ) {
        const V2TreeNodeSpec spec = treeSpecs[s * treeWidthV + v];
        const uint spineSlot = uint(treeSpecs[s * treeWidthV + 0u].dstGDPSlot);
        device const ushort* blockHist = gdpPoolBF16
            + ulong(spineSlot) * V2_GDP_SLOT_USHORTS
            + ulong(gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + V2_GDP_HIST_OFFSET;
        const uint histChan = histChannelOffset + c;
        const short ancs[3] = {spec.anc3, spec.anc2, spec.anc1};
        float taps[4];
        for (uint m = 0u; m < 3u; ++m) {
            const short a = ancs[m];
            if (a >= 0) {
                taps[m] = v2_bf16_to_f32(rawProjBF16[(ulong(s) * ulong(treeWidthV) + ulong(a)) * ulong(channelsC) + ulong(c)]);
            } else {
                const int hIdx = clamp(3 + int(a), 0, 2);
                taps[m] = v2_bf16_to_f32(blockHist[ulong(hIdx) * V2_GDP_HIST_CHANNELS + ulong(histChan)]);
            }
        }
        const ulong curIdx = (ulong(s) * ulong(treeWidthV) + ulong(v)) * ulong(channelsC) + ulong(c);
        taps[3] = v2_bf16_to_f32(rawProjBF16[curIdx]);
        device const ushort* w4 = convWeight + ulong(c) * 4ul;
        float acc = 0.0f;
        for (uint m = 0u; m < 4u; ++m) {
            acc = fma(taps[m], v2_bf16_to_f32(w4[m]), acc);
        }
        const float silu = acc / (1.0f + exp(-acc));
        convOutBF16[curIdx] = v2_f32_to_bf16_rne(silu);
        if (v != 0u) {
            device ushort* dstHist = gdpPoolBF16
                + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
                + ulong(gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                + V2_GDP_HIST_OFFSET;
            dstHist[0ul * V2_GDP_HIST_CHANNELS + ulong(histChan)] = v2_f32_to_bf16_rne(taps[1]);
            dstHist[1ul * V2_GDP_HIST_CHANNELS + ulong(histChan)] = v2_f32_to_bf16_rne(taps[2]);
            dstHist[2ul * V2_GDP_HIST_CHANNELS + ulong(histChan)] = v2_f32_to_bf16_rne(taps[3]);
        }
    }

    kernel void gdp_tree_conv1d_prep_v2(
        device const ushort*          rawProjBF16  [[buffer(0)]],
        device const ushort*          convWeight   [[buffer(1)]],
        device ushort*                gdpPoolBF16  [[buffer(2)]],
        device const V2TreeNodeSpec*  treeSpecs    [[buffer(3)]],
        device ushort*                convOutBF16  [[buffer(4)]],
        constant V2GDPConvParams&     p            [[buffer(5)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        const uint c = gid.x << 2u;
        const uint v = gid.y;
        const uint s = gid.z;
        if (c >= p.channelsC || v >= p.treeWidthV || s >= p.sessionsS) return;

        const bool alignedLayout = (p.channelsC & 3u) == 0u
            && (p.histChannelOffset & 3u) == 0u;
        if (!alignedLayout || c + 3u >= p.channelsC) {
            for (uint j = 0u; j < 4u && c + j < p.channelsC; ++j) {
                v2_gdp_conv1d_scalar(
                    rawProjBF16, convWeight, gdpPoolBF16, treeSpecs, convOutBF16,
                    p.treeWidthV, p.channelsC, p.histChannelOffset, p.gdpBlockOrdinal,
                    s, v, c + j);
            }
            return;
        }

        const V2TreeNodeSpec spec = treeSpecs[s * p.treeWidthV + v];
        const uint spineSlot = uint(treeSpecs[s * p.treeWidthV + 0u].dstGDPSlot);
        device const ushort* blockHist = gdpPoolBF16
            + ulong(spineSlot) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + V2_GDP_HIST_OFFSET;
        const uint histChan = p.histChannelOffset + c;
        const short ancs[3] = {spec.anc3, spec.anc2, spec.anc1};
        float4 taps[4];
        for (uint m = 0u; m < 3u; ++m) {
            const short a = ancs[m];
            if (a >= 0) {
                const ulong idx = (ulong(s) * ulong(p.treeWidthV) + ulong(a)) * ulong(p.channelsC) + ulong(c);
                taps[m] = v2_bf16x4_to_f32(*(device const ulong*)(rawProjBF16 + idx));
            } else {
                const int hIdx = clamp(3 + int(a), 0, 2);
                taps[m] = v2_bf16x4_to_f32(*(device const ulong*)(
                    blockHist + ulong(hIdx) * V2_GDP_HIST_CHANNELS + ulong(histChan)));
            }
        }
        const ulong curIdx = (ulong(s) * ulong(p.treeWidthV) + ulong(v)) * ulong(p.channelsC) + ulong(c);
        taps[3] = v2_bf16x4_to_f32(*(device const ulong*)(rawProjBF16 + curIdx));

        const ulong4 wp = *(device const ulong4*)(convWeight + ulong(c) * 4ul);
        const float4 w0 = float4(
            v2_gdp_bf16_weight(wp[0], 0u), v2_gdp_bf16_weight(wp[1], 0u),
            v2_gdp_bf16_weight(wp[2], 0u), v2_gdp_bf16_weight(wp[3], 0u));
        const float4 w1 = float4(
            v2_gdp_bf16_weight(wp[0], 16u), v2_gdp_bf16_weight(wp[1], 16u),
            v2_gdp_bf16_weight(wp[2], 16u), v2_gdp_bf16_weight(wp[3], 16u));
        const float4 w2 = float4(
            v2_gdp_bf16_weight(wp[0], 32u), v2_gdp_bf16_weight(wp[1], 32u),
            v2_gdp_bf16_weight(wp[2], 32u), v2_gdp_bf16_weight(wp[3], 32u));
        const float4 w3 = float4(
            v2_gdp_bf16_weight(wp[0], 48u), v2_gdp_bf16_weight(wp[1], 48u),
            v2_gdp_bf16_weight(wp[2], 48u), v2_gdp_bf16_weight(wp[3], 48u));
        float4 acc = fma(taps[0], w0, float4(0.0f));
        acc = fma(taps[1], w1, acc);
        acc = fma(taps[2], w2, acc);
        acc = fma(taps[3], w3, acc);
        float4 silu;
        silu.x = acc.x / (1.0f + exp(-acc.x));
        silu.y = acc.y / (1.0f + exp(-acc.y));
        silu.z = acc.z / (1.0f + exp(-acc.z));
        silu.w = acc.w / (1.0f + exp(-acc.w));
        *(device ulong*)(convOutBF16 + curIdx) = v2_gdp_pack_bf16x4(silu);

        if (v != 0u) {
            device ushort* dstHist = gdpPoolBF16
                + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
                + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                + V2_GDP_HIST_OFFSET;
            *(device ulong*)(dstHist + 0ul * V2_GDP_HIST_CHANNELS + ulong(histChan)) = v2_gdp_pack_bf16x4(taps[1]);
            *(device ulong*)(dstHist + 1ul * V2_GDP_HIST_CHANNELS + ulong(histChan)) = v2_gdp_pack_bf16x4(taps[2]);
            *(device ulong*)(dstHist + 2ul * V2_GDP_HIST_CHANNELS + ulong(histChan)) = v2_gdp_pack_bf16x4(taps[3]);
        }
    }

    kernel void gdp_prep_qkv_gates_v2(
        device const ushort* qConvBF16   [[buffer(0)]],
        device const ushort* kConvBF16   [[buffer(1)]],
        device const ushort* decayLogBF16[[buffer(2)]],
        device const ushort* betaLogBF16 [[buffer(3)]],
        device const ushort* aLogBF16    [[buffer(4)]],
        device const ushort* dtBiasBF16  [[buffer(5)]],
        device float*        qNormOut    [[buffer(6)]],
        device float*        kNormOut    [[buffer(7)]],
        device float*        decayOut    [[buffer(8)]],
        device float*        betaOut     [[buffer(9)]],
        constant uint&       totalM      [[buffer(10)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint h = tgid.x;
        const uint m = tgid.y;
        if (h >= 6u || m >= totalM) return;

        threadgroup float tg_sum[4];

        const float qv = v2_bf16_to_f32(qConvBF16[ulong(m) * 768ul + ulong(h) * 128ul + ulong(tid)]);
        const float qPartial = simd_sum(qv * qv);
        if (lane == 0u) tg_sum[simdId] = qPartial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qSum = (tg_sum[0] + tg_sum[2]) + (tg_sum[1] + tg_sum[3]);
        const float qScale = rsqrt(qSum + 1e-6f) * rsqrt(128.0f);
        qNormOut[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(tid)] = qv * qScale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint hh = 0u; hh < 3u; ++hh) {
            const float kv = v2_bf16_to_f32(kConvBF16[ulong(m) * 2304ul + (ulong(h) * 3ul + ulong(hh)) * 128ul + ulong(tid)]);
            const float kPartial = simd_sum(kv * kv);
            if (lane == 0u) tg_sum[simdId] = kPartial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float kSum = (tg_sum[0] + tg_sum[2]) + (tg_sum[1] + tg_sum[3]);
            const float kScale = rsqrt(kSum + 1e-6f);
            kNormOut[((ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)) * 128ul + ulong(tid)] = kv * kScale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            const float dLog = v2_bf16_to_f32(decayLogBF16[ulong(m) * 6ul + ulong(h)]);
            const float dtB  = v2_bf16_to_f32(dtBiasBF16[h]);
            const float aL   = v2_bf16_to_f32(aLogBF16[h]);
            const float x    = dLog + dtB;
            const float sp   = (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
            decayOut[(ulong(m) * 3ul + 0ul) * 6ul + ulong(h)] = precise::exp(-precise::exp(aL) * sp);
            decayOut[(ulong(m) * 3ul + 1ul) * 6ul + ulong(h)] = 1.0f;
            decayOut[(ulong(m) * 3ul + 2ul) * 6ul + ulong(h)] = 1.0f;

            for (uint hh = 0u; hh < 3u; ++hh) {
                const float bLog = v2_bf16_to_f32(betaLogBF16[ulong(m) * 18ul + ulong(h) * 3ul + ulong(hh)]);
                betaOut[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)] = 1.0f / (1.0f + precise::exp(-bLog));
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2: shuffle-reduced in-SRAM Tree-GDP (`18,432 B` total SRAM, `1` barrier per tree node!).
    // ------------------------------------------------------------------------
    kernel void gdp_tree_in_sram_bf16_v2(
        device ushort*                       gdpPoolBF16 [[buffer(0)]],
        device const V2TreeNodeSpec*         treeSpecs   [[buffer(1)]],
        device const float*                  qNormIn     [[buffer(2)]],
        device const float*                  kNormIn     [[buffer(3)]],
        device const ushort*                 vConvBF16   [[buffer(4)]],
        device const float*                  decayIn     [[buffer(5)]],
        device const float*                  betaIn      [[buffer(6)]],
        device const ushort*                 woGateBF16  [[buffer(7)]],
        device const ushort*                 oNormBF16   [[buffer(8)]],
        device ushort*                       gatedOutBF16[[buffer(9)]],
        constant V2GDPTreeRolloutParams&     p           [[buffer(10)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint h = tgid.x;
        const uint s = tgid.y;
        if (h >= 6u || s >= p.sessionsS) return;

        const uint rowBlock = lane >> 3u;       // 0..3, each owns 32 rows
        const uint colInGroup = lane & 7u;      // 0..7
        const uint col = simdId * 8u + colInGroup;
        const uint rowBase = rowBlock * 32u;

        threadgroup ushort tg_checkpoint[128][64]; // 16,384 B
        threadgroup float tg_k[3][128];            //  1,536 B
        threadgroup float tg_q[112];               //    448 B
        threadgroup float tg_norm[2][8];           //     64 B
        float sReg[32];                            // 32 FP32 registers
        int cachedNode = -999;
        int cachedSlot = -1;

        for (uint v = 0u; v < p.treeWidthV; ++v) {
            const V2TreeNodeSpec spec = treeSpecs[s * p.treeWidthV + v];
            const uint m = s * p.treeWidthV + v;
            if (int(spec.dstGDPSlot) == cachedSlot && int(v) != cachedNode && !(int(spec.parentNode) == int(v) - 1)) {
                cachedNode = -999;
                cachedSlot = -1;
            }

            if (v == 0u) {
                device const ushort* rootHead = gdpPoolBF16
                    + ulong(uint(spec.srcGDPSlot)) * V2_GDP_SLOT_USHORTS
                    + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                    + ulong(h) * 8192ul;
                for (uint r = 0u; r < 32u; ++r) {
                    sReg[r] = v2_bf16_to_f32(rootHead[(rowBase + r) * 64u + col]);
                }
            } else if (int(spec.parentNode) == int(v) - 1) {
                // `sReg[0..31]` ALREADY holds the exact BF16-rounded state of node `v - 1` (`0` DRAM/SRAM loads!).
            } else if (int(spec.parentNode) == cachedNode) {
                // `tg_checkpoint` is private threadgroup SRAM (`16 KiB`) holding `cachedNode`'s exact state
                // regardless of whether `dstGDPSlot` in DRAM was overwritten!
                for (uint r = 0u; r < 32u; ++r) {
                    sReg[r] = v2_bf16_to_f32(tg_checkpoint[rowBase + r][col]);
                }
            } else {
                device const ushort* parentHead = gdpPoolBF16
                    + ulong(uint(spec.srcGDPSlot)) * V2_GDP_SLOT_USHORTS
                    + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                    + ulong(h) * 8192ul;
                for (uint r = 0u; r < 32u; ++r) {
                    sReg[r] = v2_bf16_to_f32(parentHead[(rowBase + r) * 64u + col]);
                }
            }

            for (uint idx = tid; idx < 384u; idx += 256u) {
                const uint hh = idx >> 7u;
                const uint d = idx & 127u;
                tg_k[hh][d] = kNormIn[((ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)) * 128ul + ulong(d)];
            }
            if (tid < 112u) {
                tg_q[tid] = qNormIn[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint hh = 0u; hh < 3u; ++hh) {
                const float dec = decayIn[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)];
                const float beta = betaIn[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)];
                float part = 0.0f;
                for (uint r = 0u; r < 32u; ++r) {
                    float sg = sReg[r];
                    if (hh == 0u) {
                        sg *= dec;
                        sReg[r] = sg;
                    }
                    part = fma(sg, tg_k[hh][rowBase + r], part);
                }
                part += simd_shuffle_xor(part, 8u);
                part += simd_shuffle_xor(part, 16u);
                const float vv = v2_bf16_to_f32(vConvBF16[
                    ulong(m) * 1152ul + (ulong(h) * 3ul + ulong(hh)) * 64ul + ulong(col)]);
                const float delta = (vv - part) * beta;
                for (uint r = 0u; r < 32u; ++r) {
                    sReg[r] = fma(tg_k[hh][rowBase + r], delta, sReg[r]);
                }
            }

            device ushort* dstHead = gdpPoolBF16
                + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
                + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                + ulong(h) * 8192ul;
            const bool cacheInSRAM = (p.treeWidthV > 1u) && ((v == 0u) || (int(v) == p.secondCheckpointNode));
            float outPart = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                const uint row = rowBase + r;
                const ushort b = v2_f32_to_bf16_rne(sReg[r]);
                dstHead[row * 64u + col] = b;
                if (cacheInSRAM) tg_checkpoint[row][col] = b;
                sReg[r] = v2_bf16_to_f32(b);
                if (row < 112u) outPart = fma(sReg[r], tg_q[row], outPart);
            }

            for (uint r = 16u; r < 32u; ++r) {
                const uint row = rowBase + r;
                const float qLoaded = (rowBlock == 3u && colInGroup == 0u)
                    ? qNormIn[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(row)] : 0.0f;
                const float qTail = simd_shuffle(qLoaded, lane & ~7u);
                if (rowBlock == 3u) outPart = fma(sReg[r], qTail, outPart);
            }
            outPart += simd_shuffle_xor(outPart, 8u);
            outPart += simd_shuffle_xor(outPart, 16u);
            if (cacheInSRAM) {
                cachedNode = int(v);
                cachedSlot = int(spec.dstGDPSlot);
            }

            float g = 0.0f;
            if (rowBlock == 0u) {
                const float gl = v2_bf16_to_f32(woGateBF16[ulong(m) * 384ul + ulong(h) * 64ul + ulong(col)]);
                g = outPart * (gl / (1.0f + precise::exp(-gl)));
            }
            const float normPartial = simd_sum(g * g);
            if (lane == 0u) tg_norm[v & 1u][simdId] = normPartial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float totalSq = tg_norm[v & 1u][0] + tg_norm[v & 1u][1]
                + tg_norm[v & 1u][2] + tg_norm[v & 1u][3]
                + tg_norm[v & 1u][4] + tg_norm[v & 1u][5]
                + tg_norm[v & 1u][6] + tg_norm[v & 1u][7];
            const float invRms = rsqrt(totalSq * (1.0f / 64.0f) + 1e-5f);
            if (rowBlock == 0u) {
                const float on = v2_bf16_to_f32(oNormBF16[ulong(h) * 64ul + ulong(col)]);
                gatedOutBF16[ulong(m) * 384ul + ulong(h) * 64ul + ulong(col)] =
                    v2_f32_to_bf16_rne(g * invRms * on);
            }

            if (v + 1u < p.treeWidthV) {
                const V2TreeNodeSpec nextSpec = treeSpecs[s * p.treeWidthV + (v + 1u)];
                const bool nextUsesRegistersOrCheckpoint = (int(nextSpec.parentNode) == int(v))
                    || (int(nextSpec.parentNode) == cachedNode);
                if (!nextUsesRegistersOrCheckpoint) {
                    threadgroup_barrier(mem_flags::mem_device);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 3a & 3b: Per-Session Split-K `3`-Query Unioned NoPE `q8Group64` FlashDecoding!
    //   `v2_sparse_mqa_nope_splitk_part`: `grid = (splitK, (V+2)/3, S)`,
    //   `threadsPerThreadgroup = 128` (`4` simdgroups = `4` local Q heads).
    //   Three tree queries and all four local MQA heads share one 8-row BF16-packed
    //   `8 KiB` K/V tile (`2` passes instead of `3` for `V=5` and `V=6`, cutting DRAM reads `-33%`!).
    // ------------------------------------------------------------------------
    inline float v2_mqa_dot8(float4 qa, float4 qb, float4 ka, float4 kb) {
        float d = 0.0f;
        d = fma(qa.x, ka.x, d); d = fma(qa.y, ka.y, d);
        d = fma(qa.z, ka.z, d); d = fma(qa.w, ka.w, d);
        d = fma(qb.x, kb.x, d); d = fma(qb.y, kb.y, d);
        d = fma(qb.z, kb.z, d); d = fma(qb.w, kb.w, d);
        return d;
    }

    kernel void v2_sparse_mqa_nope_splitk_part(
        device const ushort*          qBF16          [[buffer(0)]], // [S, V, 4, 256]
        device const uchar*           tier1KVPool    [[buffer(1)]], // [totalRows, 544] (`K[272B] | V[272B]`)
        device const uint*            selectedRows   [[buffer(2)]], // [S, maxU]
        device const uint*            selectedCounts [[buffer(3)]], // [S]
        device const ushort*          treeKBF16      [[buffer(4)]], // [S, V, 256]
        device const ushort*          treeVBF16      [[buffer(5)]], // [S, V, 256]
        device const uchar*           treeMask       [[buffer(6)]], // [V * V]
        device float*                 partMaxSum     [[buffer(7)]], // [S, V, 4, 16, 2] (`max, sum`)
        device float*                 partAccV       [[buffer(8)]], // [S, V, 4, 16, 256] (`float`)
        constant V2SparseMQAParams&   p              [[buffer(9)]],
        uint3 tgid   [[threadgroup_position_in_grid]], // x = chunk, y = vPass in 0..<(V+2)/3, z = s
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]], // h = local head 0..<4
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint chunk = tgid.x;
        const uint vBase = tgid.y * 3u;
        const uint h     = simdId;
        const uint s     = tgid.z;
        if (chunk >= p.splitKChunks || s >= p.sessionsS || h >= 4u || vBase >= p.treeWidthV) return;
        const bool hasQ1 = (vBase + 1u < p.treeWidthV);
        const bool hasQ2 = (vBase + 2u < p.treeWidthV);
        const uint d0 = lane << 3u;

        threadgroup ulong tgK[8][64];
        threadgroup ulong tgV[8][64];

        const ulong qBase0 = ((ulong(s) * ulong(p.treeWidthV) + ulong(vBase)) * 4ul + ulong(h)) * 256ul + ulong(d0);
        device const ulong* qp00 = (device const ulong*)(qBF16 + qBase0);
        const float4 q00a = v2_bf16x4_to_f32(qp00[0]);
        const float4 q00b = v2_bf16x4_to_f32(qp00[1]);
        float4 q10a = float4(0.0f), q10b = float4(0.0f);
        float4 q20a = float4(0.0f), q20b = float4(0.0f);
        if (hasQ1) {
            device const ulong* qp10 = (device const ulong*)(qBF16 + qBase0 + 4ul * 256ul);
            q10a = v2_bf16x4_to_f32(qp10[0]);
            q10b = v2_bf16x4_to_f32(qp10[1]);
        }
        if (hasQ2) {
            device const ulong* qp20 = (device const ulong*)(qBF16 + qBase0 + 8ul * 256ul);
            q20a = v2_bf16x4_to_f32(qp20[0]);
            q20b = v2_bf16x4_to_f32(qp20[1]);
        }

        const uint U      = min(selectedCounts[s], p.prefixSelectedCount);
        const uint perChk = (U + p.splitKChunks - 1u) / p.splitKChunks;
        const uint uStart = min(U, chunk * perChk);
        const uint uEnd   = min(U, uStart + perChk);
        device const uint* selRowList = selectedRows + ulong(s) * ulong(p.prefixSelectedCount);

        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        float4 a00 = float4(0.0f), a01 = float4(0.0f);
        float4 a10 = float4(0.0f), a11 = float4(0.0f);
        float4 a20 = float4(0.0f), a21 = float4(0.0f);

        #define V2_MQA_UPDATE(SC, MV, SV, AA, AB, VA, VB) \
            { \
                const float d = MV - SC; \
                const float e = (MV == -INFINITY) ? 0.0f : precise::exp(-fabs(d)); \
                const float al = (d >= 0.0f) ? 1.0f : e; \
                const float be = (d >= 0.0f) ? e : 1.0f; \
                MV = fmax(MV, SC); SV = SV * al + be; \
                AA = AA * al + VA * be; \
                AB = AB * al + VB * be; \
            }

        for (uint tStart = uStart; tStart < uEnd; tStart += 8u) {
            const uint nRows = min(8u, uEnd - tStart);
            const uint totalItems = nRows * 128u;
            for (uint idx = tid; idx < totalItems; idx += 128u) {
                const uint r = idx >> 7u;
                const uint which = (idx >> 6u) & 1u;
                const uint inner = idx & 63u;
                const uint gg = inner >> 4u;
                const uint jj = inner & 15u;
                const uint physRow = selRowList[tStart + r];
                device const uchar* raw = tier1KVPool + ulong(physRow) * 544ul
                    + (which ? 272ul : 0ul) + ulong(gg) * 68ul;
                const uint sb = *(device const uint*)(raw + 64u);
                const float ks = v2_bf16_to_f32(ushort(sb & 0xFFFFu));
                const float kb = v2_bf16_to_f32(ushort((sb >> 16u) & 0xFFFFu));
                const uchar4 qb = *(device const uchar4*)(raw + jj * 4u);
                const float4 val = float4(
                    float(qb.x) * ks + kb, float(qb.y) * ks + kb,
                    float(qb.z) * ks + kb, float(qb.w) * ks + kb);
                const ulong packed = v2_gdp_pack_bf16x4(val);
                if (which) { tgV[r][gg * 16u + jj] = packed; }
                else { tgK[r][gg * 16u + jj] = packed; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < nRows; ++r) {
                const uint kIndex = lane << 1u;
                const float4 k0 = v2_bf16x4_to_f32(tgK[r][kIndex]);
                const float4 k1 = v2_bf16x4_to_f32(tgK[r][kIndex + 1u]);
                const float4 va = v2_bf16x4_to_f32(tgV[r][kIndex]);
                const float4 vb = v2_bf16x4_to_f32(tgV[r][kIndex + 1u]);
                const float sc0 = simd_sum(v2_mqa_dot8(q00a, q00b, k0, k1)) * p.scale;
                V2_MQA_UPDATE(sc0, m0, s0, a00, a01, va, vb)
                if (hasQ1) {
                    const float sc1 = simd_sum(v2_mqa_dot8(q10a, q10b, k0, k1)) * p.scale;
                    V2_MQA_UPDATE(sc1, m1, s1, a10, a11, va, vb)
                }
                if (hasQ2) {
                    const float sc2 = simd_sum(v2_mqa_dot8(q20a, q20b, k0, k1)) * p.scale;
                    V2_MQA_UPDATE(sc2, m2, s2, a20, a21, va, vb)
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Process tree/current rows in the LAST split-K chunk so the unioned reduction
        // order is: all prefix rows in order, then tree rows in order. This matches K0
        // sequential decode (where accepted ancestor rows become the tail of the prefix
        // list before the current tree row), eliminating M=1 vs M=6 softmax-order drift.
        if (chunk == p.splitKChunks - 1u) {
            for (uint v_k = 0u; v_k < p.treeWidthV; ++v_k) {
                const bool mask0 = treeMask[vBase * p.treeWidthV + v_k] != 0u;
                const bool mask1 = hasQ1 && treeMask[(vBase + 1u) * p.treeWidthV + v_k] != 0u;
                const bool mask2 = hasQ2 && treeMask[(vBase + 2u) * p.treeWidthV + v_k] != 0u;
                if (!mask0 && !mask1 && !mask2) continue;
                const ulong tkSlot = (ulong(s) * ulong(p.treeWidthV) + ulong(v_k)) * 256ul + ulong(d0);
                device const ulong* tk = (device const ulong*)(treeKBF16 + tkSlot);
                const float4 ka = v2_bf16x4_to_f32(tk[0]);
                const float4 kb = v2_bf16x4_to_f32(tk[1]);
                device const ulong* tv = (device const ulong*)(treeVBF16 + tkSlot);
                const float4 va = v2_bf16x4_to_f32(tv[0]);
                const float4 vb = v2_bf16x4_to_f32(tv[1]);
                const bool needQ8 = (mask0 && v_k < vBase)
                    || (mask1 && v_k < vBase + 1u)
                    || (mask2 && v_k < vBase + 2u);
                float4 kaQ = ka, kbQ = kb, vaQ = va, vbQ = vb;
                // For ancestor tree rows, replicate the exact `q8Group64` quantize + BF16-round
                // path used when K/V rows live in the Tier-1 prefix pool. Self rows stay raw BF16
                // (matching K0's current-token raw tree row) so M=6 tree verification matches K0
                // sequential decode for the same accepted path.
                if (needQ8) {
                    #define V3_TREE_Q8_LOCAL(TA, TB, OMIN, OMAX) \
                        { \
                            const float lmin = fmin(fmin(fmin((TA).x, (TA).y), fmin((TA).z, (TA).w)), \
                                                   fmin(fmin((TB).x, (TB).y), fmin((TB).z, (TB).w))); \
                            const float lmax = fmax(fmax(fmax((TA).x, (TA).y), fmax((TA).z, (TA).w)), \
                                                   fmax(fmax((TB).x, (TB).y), fmax((TB).z, (TB).w))); \
                            OMIN = fmin(OMIN, lmin); OMAX = fmax(OMAX, lmax); \
                        }
                    float kmin = INFINITY, kmax = -INFINITY;
                    V3_TREE_Q8_LOCAL(ka, kb, kmin, kmax)
                    float vmin = INFINITY, vmax = -INFINITY;
                    V3_TREE_Q8_LOCAL(va, vb, vmin, vmax)
                    #undef V3_TREE_Q8_LOCAL
                    kmin = fmin(kmin, simd_shuffle_xor(kmin, 1u)); kmax = fmax(kmax, simd_shuffle_xor(kmax, 1u));
                    kmin = fmin(kmin, simd_shuffle_xor(kmin, 2u)); kmax = fmax(kmax, simd_shuffle_xor(kmax, 2u));
                    kmin = fmin(kmin, simd_shuffle_xor(kmin, 4u)); kmax = fmax(kmax, simd_shuffle_xor(kmax, 4u));
                    vmin = fmin(vmin, simd_shuffle_xor(vmin, 1u)); vmax = fmax(vmax, simd_shuffle_xor(vmax, 1u));
                    vmin = fmin(vmin, simd_shuffle_xor(vmin, 2u)); vmax = fmax(vmax, simd_shuffle_xor(vmax, 2u));
                    vmin = fmin(vmin, simd_shuffle_xor(vmin, 4u)); vmax = fmax(vmax, simd_shuffle_xor(vmax, 4u));
                    const ushort kBB = v2_f32_to_bf16_rne(kmin);
                    const float kBF = v2_bf16_to_f32(kBB);
                    const ushort kSB = (kmax > kBF) ? v2_f32_to_bf16_rne((kmax - kBF) * (1.0f / 255.0f)) : 0u;
                    const float kSF = v2_bf16_to_f32(kSB);
                    const float kInv = (kSF > 0.0f) ? (1.0f / kSF) : 0.0f;
                    const ushort vBB = v2_f32_to_bf16_rne(vmin);
                    const float vBF = v2_bf16_to_f32(vBB);
                    const ushort vSB = (vmax > vBF) ? v2_f32_to_bf16_rne((vmax - vBF) * (1.0f / 255.0f)) : 0u;
                    const float vSF = v2_bf16_to_f32(vSB);
                    const float vInv = (vSF > 0.0f) ? (1.0f / vSF) : 0.0f;
                    #define V3_TREE_Q8_ROUND(V, SF, INV, BF) \
                        (float(uchar((SF > 0.0f) ? clamp(rint(((V) - (BF)) * (INV)), 0.0f, 255.0f) : 0.0f)) * (SF) + (BF))
                    kaQ = v2_bf16x4_to_f32(v2_gdp_pack_bf16x4(float4(
                        V3_TREE_Q8_ROUND(ka.x, kSF, kInv, kBF), V3_TREE_Q8_ROUND(ka.y, kSF, kInv, kBF),
                        V3_TREE_Q8_ROUND(ka.z, kSF, kInv, kBF), V3_TREE_Q8_ROUND(ka.w, kSF, kInv, kBF))));
                    kbQ = v2_bf16x4_to_f32(v2_gdp_pack_bf16x4(float4(
                        V3_TREE_Q8_ROUND(kb.x, kSF, kInv, kBF), V3_TREE_Q8_ROUND(kb.y, kSF, kInv, kBF),
                        V3_TREE_Q8_ROUND(kb.z, kSF, kInv, kBF), V3_TREE_Q8_ROUND(kb.w, kSF, kInv, kBF))));
                    vaQ = v2_bf16x4_to_f32(v2_gdp_pack_bf16x4(float4(
                        V3_TREE_Q8_ROUND(va.x, vSF, vInv, vBF), V3_TREE_Q8_ROUND(va.y, vSF, vInv, vBF),
                        V3_TREE_Q8_ROUND(va.z, vSF, vInv, vBF), V3_TREE_Q8_ROUND(va.w, vSF, vInv, vBF))));
                    vbQ = v2_bf16x4_to_f32(v2_gdp_pack_bf16x4(float4(
                        V3_TREE_Q8_ROUND(vb.x, vSF, vInv, vBF), V3_TREE_Q8_ROUND(vb.y, vSF, vInv, vBF),
                        V3_TREE_Q8_ROUND(vb.z, vSF, vInv, vBF), V3_TREE_Q8_ROUND(vb.w, vSF, vInv, vBF))));
                    #undef V3_TREE_Q8_ROUND
                }
                if (mask0) {
                    const bool self0 = (v_k == vBase);
                    if (self0) {
                        const float sc0 = simd_sum(v2_mqa_dot8(q00a, q00b, ka, kb)) * p.scale;
                        V2_MQA_UPDATE(sc0, m0, s0, a00, a01, va, vb)
                    } else {
                        const float sc0 = simd_sum(v2_mqa_dot8(q00a, q00b, kaQ, kbQ)) * p.scale;
                        V2_MQA_UPDATE(sc0, m0, s0, a00, a01, vaQ, vbQ)
                    }
                }
                if (mask1) {
                    const bool self1 = (v_k == vBase + 1u);
                    if (self1) {
                        const float sc1 = simd_sum(v2_mqa_dot8(q10a, q10b, ka, kb)) * p.scale;
                        V2_MQA_UPDATE(sc1, m1, s1, a10, a11, va, vb)
                    } else {
                        const float sc1 = simd_sum(v2_mqa_dot8(q10a, q10b, kaQ, kbQ)) * p.scale;
                        V2_MQA_UPDATE(sc1, m1, s1, a10, a11, vaQ, vbQ)
                    }
                }
                if (mask2) {
                    const bool self2 = (v_k == vBase + 2u);
                    if (self2) {
                        const float sc2 = simd_sum(v2_mqa_dot8(q20a, q20b, ka, kb)) * p.scale;
                        V2_MQA_UPDATE(sc2, m2, s2, a20, a21, va, vb)
                    } else {
                        const float sc2 = simd_sum(v2_mqa_dot8(q20a, q20b, kaQ, kbQ)) * p.scale;
                        V2_MQA_UPDATE(sc2, m2, s2, a20, a21, vaQ, vbQ)
                    }
                }
            }
        }
        #undef V2_MQA_UPDATE

        const ulong slot0 = ((ulong(s) * ulong(p.treeWidthV) + ulong(vBase)) * 4ul + ulong(h)) * 16ul + ulong(chunk);
        if (lane == 0u) {
            partMaxSum[slot0 * 2ul] = m0;
            partMaxSum[slot0 * 2ul + 1ul] = s0;
        }
        device float4* out0 = (device float4*)(partAccV + slot0 * 256ul + ulong(d0));
        out0[0] = a00;
        out0[1] = a01;
        if (hasQ1) {
            const ulong slot1 = slot0 + 4ul * 16ul;
            if (lane == 0u) {
                partMaxSum[slot1 * 2ul] = m1;
                partMaxSum[slot1 * 2ul + 1ul] = s1;
            }
            device float4* out1 = (device float4*)(partAccV + slot1 * 256ul + ulong(d0));
            out1[0] = a10;
            out1[1] = a11;
        }
        if (hasQ2) {
            const ulong slot2 = slot0 + 8ul * 16ul;
            if (lane == 0u) {
                partMaxSum[slot2 * 2ul] = m2;
                partMaxSum[slot2 * 2ul + 1ul] = s2;
            }
            device float4* out2 = (device float4*)(partAccV + slot2 * 256ul + ulong(d0));
            out2[0] = a20;
            out2[1] = a21;
        }
    }

    kernel void gdp_tree_conv1d_qkv_fused_v2(
        device const ushort*                 qRawBF16   [[buffer(0)]],
        device const ushort*                 kRawBF16   [[buffer(1)]],
        device const ushort*                 vRawBF16   [[buffer(2)]],
        device const ushort*                 qConvW     [[buffer(3)]],
        device const ushort*                 kConvW     [[buffer(4)]],
        device const ushort*                 vConvW     [[buffer(5)]],
        device ushort*                       gdpPoolBF16[[buffer(6)]],
        device const V2TreeNodeSpec*         treeSpecs  [[buffer(7)]],
        device ushort*                       qOutBF16   [[buffer(8)]],
        device ushort*                       kOutBF16   [[buffer(9)]],
        device ushort*                       vOutBF16   [[buffer(10)]],
        constant V2GDPFusedQKVConvParams&    p          [[buffer(11)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        const uint gChan = gid.x << 2u; // 0, 4, ..., 4220 (`768 + 2304 + 1152 = 4224` channels!)
        const uint v     = gid.y;
        const uint s     = gid.z;
        if (gChan >= 4224u || v >= p.treeWidthV || s >= p.sessionsS) return;

        device const ushort* rawBase = nullptr;
        device const ushort* cwBase  = nullptr;
        device ushort*       outBase = nullptr;
        uint localC = 0u;
        uint chanC  = 0u;
        if (gChan < 768u) {
            rawBase = qRawBF16; cwBase = qConvW; outBase = qOutBF16;
            localC = gChan; chanC = 768u;
        } else if (gChan < 3072u) {
            rawBase = kRawBF16; cwBase = kConvW; outBase = kOutBF16;
            localC = gChan - 768u; chanC = 2304u;
        } else {
            rawBase = vRawBF16; cwBase = vConvW; outBase = vOutBF16;
            localC = gChan - 3072u; chanC = 1152u;
        }

        const V2TreeNodeSpec spec = treeSpecs[s * p.treeWidthV + v];
        const uint spineSlot = uint(treeSpecs[s * p.treeWidthV + 0u].dstGDPSlot);
        device const ushort* blockHist = gdpPoolBF16
            + ulong(spineSlot) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + V2_GDP_HIST_OFFSET;

        const short ancs[3] = {spec.anc3, spec.anc2, spec.anc1};
        float4 taps[4];
        for (uint m = 0u; m < 3u; ++m) {
            const short a = ancs[m];
            if (a >= 0) {
                const ulong idx = (ulong(s) * ulong(p.treeWidthV) + ulong(a)) * ulong(chanC) + ulong(localC);
                taps[m] = v2_bf16x4_to_f32(*(device const ulong*)(rawBase + idx));
            } else {
                const int hIdx = clamp(3 + int(a), 0, 2);
                taps[m] = v2_bf16x4_to_f32(*(device const ulong*)(
                    blockHist + ulong(hIdx) * V2_GDP_HIST_CHANNELS + ulong(gChan)));
            }
        }
        const ulong curIdx = (ulong(s) * ulong(p.treeWidthV) + ulong(v)) * ulong(chanC) + ulong(localC);
        taps[3] = v2_bf16x4_to_f32(*(device const ulong*)(rawBase + curIdx));

        const ulong4 wp = *(device const ulong4*)(cwBase + ulong(localC) * 4ul);
        const float4 w0 = float4(
            v2_gdp_bf16_weight(wp[0], 0u), v2_gdp_bf16_weight(wp[1], 0u),
            v2_gdp_bf16_weight(wp[2], 0u), v2_gdp_bf16_weight(wp[3], 0u));
        const float4 w1 = float4(
            v2_gdp_bf16_weight(wp[0], 16u), v2_gdp_bf16_weight(wp[1], 16u),
            v2_gdp_bf16_weight(wp[2], 16u), v2_gdp_bf16_weight(wp[3], 16u));
        const float4 w2 = float4(
            v2_gdp_bf16_weight(wp[0], 32u), v2_gdp_bf16_weight(wp[1], 32u),
            v2_gdp_bf16_weight(wp[2], 32u), v2_gdp_bf16_weight(wp[3], 32u));
        const float4 w3 = float4(
            v2_gdp_bf16_weight(wp[0], 48u), v2_gdp_bf16_weight(wp[1], 48u),
            v2_gdp_bf16_weight(wp[2], 48u), v2_gdp_bf16_weight(wp[3], 48u));
        float4 acc = fma(taps[0], w0, float4(0.0f));
        acc = fma(taps[1], w1, acc);
        acc = fma(taps[2], w2, acc);
        acc = fma(taps[3], w3, acc);
        float4 silu;
        silu.x = acc.x / (1.0f + exp(-acc.x));
        silu.y = acc.y / (1.0f + exp(-acc.y));
        silu.z = acc.z / (1.0f + exp(-acc.z));
        silu.w = acc.w / (1.0f + exp(-acc.w));
        *(device ulong*)(outBase + curIdx) = v2_gdp_pack_bf16x4(silu);

        if (v != 0u && (p.linearChainOnlyTerminalHistory == 0u || v + 1u == p.treeWidthV)) {
            device ushort* dstHist = gdpPoolBF16
                + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
                + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                + V2_GDP_HIST_OFFSET;
            *(device ulong*)(dstHist + 0ul * V2_GDP_HIST_CHANNELS + ulong(gChan)) = v2_gdp_pack_bf16x4(taps[1]);
            *(device ulong*)(dstHist + 1ul * V2_GDP_HIST_CHANNELS + ulong(gChan)) = v2_gdp_pack_bf16x4(taps[2]);
            *(device ulong*)(dstHist + 2ul * V2_GDP_HIST_CHANNELS + ulong(gChan)) = v2_gdp_pack_bf16x4(taps[3]);
        } else if (v == 0u && p.treeWidthV == 1u && p.linearChainOnlyTerminalHistory == 2u) {
            device ushort* dstHist = gdpPoolBF16
                + ulong(spineSlot) * V2_GDP_SLOT_USHORTS
                + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                + V2_GDP_HIST_OFFSET;
            *(device ulong*)(dstHist + 0ul * V2_GDP_HIST_CHANNELS + ulong(gChan)) = v2_gdp_pack_bf16x4(taps[1]);
            *(device ulong*)(dstHist + 1ul * V2_GDP_HIST_CHANNELS + ulong(gChan)) = v2_gdp_pack_bf16x4(taps[2]);
            *(device ulong*)(dstHist + 2ul * V2_GDP_HIST_CHANNELS + ulong(gChan)) = v2_gdp_pack_bf16x4(taps[3]);
        }
    }

    kernel void v2_sparse_mqa_nope_unioned_q8(
        device const float*           partMaxSum  [[buffer(0)]], // [S, V, 4, 16, 2]
        device const float*           partAccV    [[buffer(1)]], // [S, V, 4, 16, 256] (`float`)
        device ushort*                attnOutBF16 [[buffer(2)]], // [S, V, 4, 256]
        constant V2SparseMQAParams&   p           [[buffer(3)]],
        uint3 tgid [[threadgroup_position_in_grid]], // x = qCombo in 0..<(4*V), y = s in 0..<S
        uint  d    [[thread_index_in_threadgroup]]   // d in 0..<256
    ) {
        const uint qCombo = tgid.x;
        const uint s      = tgid.y;
        if (qCombo >= p.treeWidthV * 4u || s >= p.sessionsS || d >= 256u) return;

        const uint v_q = qCombo >> 2u;
        const uint h   = qCombo & 3u;
        const ulong baseSlot = ((ulong(s) * ulong(p.treeWidthV) + ulong(v_q)) * 4ul + ulong(h)) * 16ul;

        float gMax = -INFINITY;
        for (uint c = 0u; c < p.splitKChunks; ++c) {
            gMax = fmax(gMax, partMaxSum[(baseSlot + c) * 2ul + 0ul]);
        }
        float totSum = 0.0f;
        float totVal = 0.0f;
        for (uint c = 0u; c < p.splitKChunks; ++c) {
            const float cm = partMaxSum[(baseSlot + c) * 2ul + 0ul];
            const float cs = partMaxSum[(baseSlot + c) * 2ul + 1ul];
            if (cs > 0.0f && cm > -INFINITY) {
                const float w = precise::exp(cm - gMax);
                totSum += cs * w;
                totVal += partAccV[(baseSlot + c) * 256ul + d] * w;
            }
        }
        const float out = totVal / fmax(totSum, 1e-20f);
        attnOutBF16[((ulong(s) * ulong(p.treeWidthV) + ulong(v_q)) * 4ul + ulong(h)) * 256ul + d] = v2_f32_to_bf16_rne(out);
    }

    // ------------------------------------------------------------------------
    // V3-IDEA-34: V=1-specialized high-occupancy GDP rollout.
    // Columns are independent during the recurrence, so two 128-thread TGs per
    // head (32 columns each, 12 TGs at S=1) saturate all GPU cores with only
    // ~2 KiB threadgroup SRAM (vs 18 KiB single-TG `gdp_tree_in_sram_bf16_v2`).
    // Raw float gates go to `gateFloatOut`; a tiny epilogue reproduces the exact
    // 8-simdgroup norm reduction order and writes gatedOutBF16.
    // ------------------------------------------------------------------------
    kernel void gdp_k0_v1_colhalf_bf16(
        device ushort*                       gdpPoolBF16 [[buffer(0)]],
        device const V2TreeNodeSpec*         treeSpecs   [[buffer(1)]],
        device const float*                  qNormIn     [[buffer(2)]],
        device const float*                  kNormIn     [[buffer(3)]],
        device const ushort*                 vConvBF16   [[buffer(4)]],
        device const float*                  decayIn     [[buffer(5)]],
        device const float*                  betaIn      [[buffer(6)]],
        device const ushort*                 woGateBF16  [[buffer(7)]],
        device const ushort*                 oNormBF16   [[buffer(8)]],
        device ushort*                       gatedOutBF16[[buffer(9)]],
        device float*                        gateFloatOut[[buffer(10)]],
        constant V2GDPTreeRolloutParams&     p           [[buffer(11)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint h = tgid.x >> 1u;
        const uint colHalf = tgid.x & 1u;
        const uint s = tgid.y;
        if (h >= 6u || s >= p.sessionsS) return;

        const uint rowBlock = lane >> 3u;       // 0..3, each owns 32 rows
        const uint colInGroup = lane & 7u;      // 0..7
        const uint col = colHalf * 32u + simdId * 8u + colInGroup;
        const uint rowBase = rowBlock * 32u;
        const uint m = s;

        threadgroup float tg_k[3][128];
        threadgroup float tg_q[112];

        const V2TreeNodeSpec spec = treeSpecs[m];
        device const ushort* rootHead = gdpPoolBF16
            + ulong(uint(spec.srcGDPSlot)) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + ulong(h) * 8192ul;
        float sReg[32];
        for (uint r = 0u; r < 32u; ++r) {
            sReg[r] = v2_bf16_to_f32(rootHead[(rowBase + r) * 64u + col]);
        }

        for (uint idx = tid; idx < 384u; idx += 128u) {
            const uint hh = idx >> 7u;
            const uint d = idx & 127u;
            tg_k[hh][d] = kNormIn[((ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)) * 128ul + ulong(d)];
        }
        if (tid < 112u) {
            tg_q[tid] = qNormIn[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint hh = 0u; hh < 3u; ++hh) {
            const float dec = decayIn[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)];
            const float beta = betaIn[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)];
            float part = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                float sg = sReg[r];
                if (hh == 0u) {
                    sg *= dec;
                    sReg[r] = sg;
                }
                part = fma(sg, tg_k[hh][rowBase + r], part);
            }
            part += simd_shuffle_xor(part, 8u);
            part += simd_shuffle_xor(part, 16u);
            const float vv = v2_bf16_to_f32(vConvBF16[
                ulong(m) * 1152ul + (ulong(h) * 3ul + ulong(hh)) * 64ul + ulong(col)]);
            const float delta = (vv - part) * beta;
            for (uint r = 0u; r < 32u; ++r) {
                sReg[r] = fma(tg_k[hh][rowBase + r], delta, sReg[r]);
            }
        }

        device ushort* dstHead = gdpPoolBF16
            + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + ulong(h) * 8192ul;
        float outPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            const uint row = rowBase + r;
            const ushort b = v2_f32_to_bf16_rne(sReg[r]);
            dstHead[row * 64u + col] = b;
            sReg[r] = v2_bf16_to_f32(b);
            if (row < 112u) outPart = fma(sReg[r], tg_q[row], outPart);
        }
        for (uint r = 16u; r < 32u; ++r) {
            const uint row = rowBase + r;
            const float qLoaded = (rowBlock == 3u && colInGroup == 0u)
                ? qNormIn[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(row)] : 0.0f;
            const float qTail = simd_shuffle(qLoaded, lane & ~7u);
            if (rowBlock == 3u) outPart = fma(sReg[r], qTail, outPart);
        }
        outPart += simd_shuffle_xor(outPart, 8u);
        outPart += simd_shuffle_xor(outPart, 16u);

        if (rowBlock == 0u) {
            const float gl = v2_bf16_to_f32(woGateBF16[ulong(m) * 384ul + ulong(h) * 64ul + ulong(col)]);
            const float g = outPart * (gl / (1.0f + precise::exp(-gl)));
            gateFloatOut[ulong(m) * 384ul + ulong(h) * 64ul + ulong(col)] = g;
        }
    }

    // `V3-IDEA-34` fused `gdp_prep_qkv_gates_v2` + `gdp_k0_v1_colhalf_bf16`
    // (`treeWidthV == 1`, `sessionsS == batchM`): computes the exact 4-simdgroup
    // q/k RMS normalization and gate activations locally from raw conv outputs,
    // removing the 32 per-step prep dispatches + F32 norm/decay scratch traffic.
    kernel void gdp_k0_v1_colhalf_fused_prep_bf16(
        device ushort*                       gdpPoolBF16 [[buffer(0)]],
        device const V2TreeNodeSpec*         treeSpecs   [[buffer(1)]],
        device const ushort*                 qConvBF16   [[buffer(2)]],
        device const ushort*                 kConvBF16   [[buffer(3)]],
        device const ushort*                 decayLogBF16[[buffer(4)]],
        device const ushort*                 betaLogBF16 [[buffer(5)]],
        device const ushort*                 aLogBF16    [[buffer(6)]],
        device const ushort*                 dtBiasBF16  [[buffer(7)]],
        device const ushort*                 vConvBF16   [[buffer(8)]],
        device const ushort*                 woGateBF16  [[buffer(9)]],
        device const ushort*                 oNormBF16   [[buffer(10)]],
        device ushort*                       gatedOutBF16[[buffer(11)]],
        device float*                        gateFloatOut[[buffer(12)]],
        constant V2GDPTreeRolloutParams&     p           [[buffer(13)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint h = tgid.x >> 1u;
        const uint colHalf = tgid.x & 1u;
        const uint s = tgid.y;
        if (h >= 6u || s >= p.sessionsS) return;

        const uint rowBlock = lane >> 3u;
        const uint colInGroup = lane & 7u;
        const uint col = colHalf * 32u + simdId * 8u + colInGroup;
        const uint rowBase = rowBlock * 32u;
        const uint m = s;

        threadgroup float tg_k[3][128];
        threadgroup float tg_q[128];
        threadgroup float tg_sum[4][4];
        threadgroup float tg_decay[3];
        threadgroup float tg_beta[3];

        // Exact `gdp_prep_qkv_gates_v2` reductions: 4 simdgroups of 32 channels,
        // sum order `(s0+s2)+(s1+s3)` for q/k norm and same `precise::exp/log`.
        // Reduce q + all 3 k heads in parallel into `tg_sum[0..3]` with only 2 barriers.
        const float qv = v2_bf16_to_f32(qConvBF16[ulong(m) * 768ul + ulong(h) * 128ul + ulong(tid)]);
        const float k0 = v2_bf16_to_f32(kConvBF16[ulong(m) * 2304ul + (ulong(h) * 3ul + 0ul) * 128ul + ulong(tid)]);
        const float k1 = v2_bf16_to_f32(kConvBF16[ulong(m) * 2304ul + (ulong(h) * 3ul + 1ul) * 128ul + ulong(tid)]);
        const float k2 = v2_bf16_to_f32(kConvBF16[ulong(m) * 2304ul + (ulong(h) * 3ul + 2ul) * 128ul + ulong(tid)]);
        const float qPartial = simd_sum(qv * qv);
        const float kP0 = simd_sum(k0 * k0);
        const float kP1 = simd_sum(k1 * k1);
        const float kP2 = simd_sum(k2 * k2);
        if (lane == 0u) {
            tg_sum[0][simdId] = qPartial;
            tg_sum[1][simdId] = kP0;
            tg_sum[2][simdId] = kP1;
            tg_sum[3][simdId] = kP2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qSum = (tg_sum[0][0] + tg_sum[0][2]) + (tg_sum[0][1] + tg_sum[0][3]);
        const float qScale = rsqrt(qSum + 1e-6f) * rsqrt(128.0f);
        tg_q[tid] = qv * qScale;
        const float kSum0 = (tg_sum[1][0] + tg_sum[1][2]) + (tg_sum[1][1] + tg_sum[1][3]);
        const float kSum1 = (tg_sum[2][0] + tg_sum[2][2]) + (tg_sum[2][1] + tg_sum[2][3]);
        const float kSum2 = (tg_sum[3][0] + tg_sum[3][2]) + (tg_sum[3][1] + tg_sum[3][3]);
        tg_k[0][tid] = k0 * rsqrt(kSum0 + 1e-6f);
        tg_k[1][tid] = k1 * rsqrt(kSum1 + 1e-6f);
        tg_k[2][tid] = k2 * rsqrt(kSum2 + 1e-6f);

        if (tid == 0u) {
            const float dLog = v2_bf16_to_f32(decayLogBF16[ulong(m) * 6ul + ulong(h)]);
            const float dtB = v2_bf16_to_f32(dtBiasBF16[h]);
            const float aL = v2_bf16_to_f32(aLogBF16[h]);
            const float x = dLog + dtB;
            const float sp = (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
            tg_decay[0] = precise::exp(-precise::exp(aL) * sp);
            tg_decay[1] = 1.0f;
            tg_decay[2] = 1.0f;
            for (uint hh = 0u; hh < 3u; ++hh) {
                const float bLog = v2_bf16_to_f32(betaLogBF16[
                    ulong(m) * 18ul + ulong(h) * 3ul + ulong(hh)]);
                tg_beta[hh] = 1.0f / (1.0f + precise::exp(-bLog));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const V2TreeNodeSpec spec = treeSpecs[m];
        device const ushort* rootHead = gdpPoolBF16
            + ulong(uint(spec.srcGDPSlot)) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + ulong(h) * 8192ul;
        float sReg[32];
        for (uint r = 0u; r < 32u; ++r) {
            sReg[r] = v2_bf16_to_f32(rootHead[(rowBase + r) * 64u + col]);
        }

        for (uint hh = 0u; hh < 3u; ++hh) {
            const float dec = tg_decay[hh];
            const float beta = tg_beta[hh];
            float part = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                float sg = sReg[r];
                if (hh == 0u) {
                    sg *= dec;
                    sReg[r] = sg;
                }
                part = fma(sg, tg_k[hh][rowBase + r], part);
            }
            part += simd_shuffle_xor(part, 8u);
            part += simd_shuffle_xor(part, 16u);
            const float vv = v2_bf16_to_f32(vConvBF16[
                ulong(m) * 1152ul + (ulong(h) * 3ul + ulong(hh)) * 64ul + ulong(col)]);
            const float delta = (vv - part) * beta;
            for (uint r = 0u; r < 32u; ++r) {
                sReg[r] = fma(tg_k[hh][rowBase + r], delta, sReg[r]);
            }
        }

        device ushort* dstHead = gdpPoolBF16
            + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + ulong(h) * 8192ul;
        float outPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            const uint row = rowBase + r;
            const ushort b = v2_f32_to_bf16_rne(sReg[r]);
            dstHead[row * 64u + col] = b;
            sReg[r] = v2_bf16_to_f32(b);
            if (row < 112u) outPart = fma(sReg[r], tg_q[row], outPart);
        }
        for (uint r = 16u; r < 32u; ++r) {
            const uint row = rowBase + r;
            if (rowBlock == 3u) outPart = fma(sReg[r], tg_q[row], outPart);
        }
        outPart += simd_shuffle_xor(outPart, 8u);
        outPart += simd_shuffle_xor(outPart, 16u);

        if (rowBlock == 0u) {
            const float gl = v2_bf16_to_f32(woGateBF16[ulong(m) * 384ul + ulong(h) * 64ul + ulong(col)]);
            const float g = outPart * (gl / (1.0f + precise::exp(-gl)));
            gateFloatOut[ulong(m) * 384ul + ulong(h) * 64ul + ulong(col)] = g;
        }
    }

    kernel void gdp_k0_v1_norm_epilogue_bf16(
        device const float*                  gateFloatIn [[buffer(0)]],
        device const ushort*                 oNormBF16   [[buffer(1)]],
        device ushort*                       gatedOutBF16[[buffer(2)]],
        constant V2GDPTreeRolloutParams&     p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        (void)tid;
        const uint h = tgid.x;
        const uint s = tgid.y;
        if (h >= 6u || s >= p.sessionsS) return;
        const uint rowBlock = lane >> 3u;
        const uint colInGroup = lane & 7u;
        const uint col = simdId * 8u + colInGroup;

        threadgroup float tg_norm[8];
        const float g = (rowBlock == 0u)
            ? gateFloatIn[ulong(s) * 384ul + ulong(h) * 64ul + ulong(col)]
            : 0.0f;
        const float normPartial = simd_sum(g * g);
        if (lane == 0u) tg_norm[simdId] = normPartial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float totalSq = tg_norm[0] + tg_norm[1] + tg_norm[2] + tg_norm[3]
            + tg_norm[4] + tg_norm[5] + tg_norm[6] + tg_norm[7];
        const float invRms = rsqrt(totalSq * (1.0f / 64.0f) + 1e-5f);
        if (rowBlock == 0u) {
            const float on = v2_bf16_to_f32(oNormBF16[ulong(h) * 64ul + ulong(col)]);
            gatedOutBF16[ulong(s) * 384ul + ulong(h) * 64ul + ulong(col)] =
                v2_f32_to_bf16_rne(g * invRms * on);
        }
    }
    """
}

/// Precompiled compute pipeline state bundle for `V2-M2.3` `Tree-GDP` and NoPE Sparse MQA kernels.
public final class TreeGDPAndSparseMQAPipelines: @unchecked Sendable {
    public let gdpTreeConv1DPSO: MTLComputePipelineState
    public let gdpTreeConv1DFusedQKVPSO: MTLComputePipelineState
    public let gdpPrepQKVAndGatesPSO: MTLComputePipelineState
    public let gdpTreeInSRAMPSO: MTLComputePipelineState
    public let gdpK0V1ColHalfPSO: MTLComputePipelineState
    public let gdpK0V1FusedPrepPSO: MTLComputePipelineState
    public let gdpK0V1NormEpiloguePSO: MTLComputePipelineState
    public let sparseMQANoPESplitKPartPSO: MTLComputePipelineState
    public let sparseMQANoPEUnionedQ8PSO: MTLComputePipelineState

    public init(shaderLibrary: V2ShaderLibrary) throws {
        let dev = shaderLibrary.device
        let lib = shaderLibrary.library

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(
                    domain: "TreeGDPAndSparseMQAPipelines",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "missing Metal function \(name)"]
                )
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        self.gdpTreeConv1DPSO = try makePSO("gdp_tree_conv1d_prep_v2")
        self.gdpTreeConv1DFusedQKVPSO = try makePSO("gdp_tree_conv1d_qkv_fused_v2")
        self.gdpPrepQKVAndGatesPSO = try makePSO("gdp_prep_qkv_gates_v2")
        self.gdpTreeInSRAMPSO = try makePSO("gdp_tree_in_sram_bf16_v2")
        self.gdpK0V1ColHalfPSO = try makePSO("gdp_k0_v1_colhalf_bf16")
        self.gdpK0V1FusedPrepPSO = try makePSO("gdp_k0_v1_colhalf_fused_prep_bf16")
        self.gdpK0V1NormEpiloguePSO = try makePSO("gdp_k0_v1_norm_epilogue_bf16")
        self.sparseMQANoPESplitKPartPSO = try makePSO("v2_sparse_mqa_nope_splitk_part")
        self.sparseMQANoPEUnionedQ8PSO = try makePSO("v2_sparse_mqa_nope_unioned_q8")
    }
}
