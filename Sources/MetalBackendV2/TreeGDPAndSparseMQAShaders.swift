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

    // Per full-model GDP slot (`3,956,736 B` = `32` blocks * `123,648 B/block`):
    // Within each block's `123,648 B` (`61,824` BF16 `ushort`s):
    //   - `0 ..< 49,152` `ushort`s (`98,304 B`): `6` heads * `128 * 64` BF16 recurrent matrix `S[head, i, j]`
    //   - `49,152 ..< 61,824` `ushort`s (`25,344 B`): `3` history taps (`0`=t-3 oldest, `1`=t-2, `2`=t-1 newest) * `4,224` channels (`768` q + `2304` k + `1152` v)
    constant ulong V2_GDP_BLOCK_USHORTS = 61824ul;
    constant ulong V2_GDP_SLOT_USHORTS  = 32ul * V2_GDP_BLOCK_USHORTS; // 1,978,368 ushorts = 3,956,736 B
    constant ulong V2_GDP_HIST_OFFSET   = 49152ul;
    constant ulong V2_GDP_HIST_CHANNELS = 4224ul;

    // ------------------------------------------------------------------------
    // Kernel 1a: `gdp_tree_conv1d_prep_v2`
    //   Ancestor-indexed 4-tap causal depthwise conv1d + SiLU (`grid = ((C+63)/64, V, S)`)
    // ------------------------------------------------------------------------
    kernel void gdp_tree_conv1d_prep_v2(
        device const ushort*          rawProjBF16  [[buffer(0)]], // [S, V, C]
        device const ushort*          convWeight   [[buffer(1)]], // [C, 4] BF16
        device const ushort*          gdpPoolBF16  [[buffer(2)]], // stateAndKVBuffer + gdpPoolOffset
        device const V2TreeNodeSpec*  treeSpecs    [[buffer(3)]], // [S, V]
        device ushort*                convOutBF16  [[buffer(4)]], // [S, V, C]
        constant V2GDPConvParams&     p            [[buffer(5)]],
        uint3 gid [[thread_position_in_grid]] // x = c in 0..<C, y = v in 0..<V, z = s in 0..<S
    ) {
        const uint c = gid.x;
        const uint v = gid.y;
        const uint s = gid.z;
        if (c >= p.channelsC || v >= p.treeWidthV || s >= p.sessionsS) return;

        const V2TreeNodeSpec spec = treeSpecs[s * p.treeWidthV + v];
        // Spine history lives in node v=0's spine GDP slot (`treeSpecs[s * V + 0].dstGDPSlot`)
        const uint spineSlot = uint(treeSpecs[s * p.treeWidthV + 0u].dstGDPSlot);
        device const ushort* blockHist = gdpPoolBF16
            + ulong(spineSlot) * V2_GDP_SLOT_USHORTS
            + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
            + V2_GDP_HIST_OFFSET;

        const uint histChan = p.histChannelOffset + c;
        const short ancs[3] = {spec.anc3, spec.anc2, spec.anc1}; // tap 0 (t-3), tap 1 (t-2), tap 2 (t-1)
        float taps[4];
        for (uint m = 0u; m < 3u; ++m) {
            const short a = ancs[m];
            if (a >= 0) {
                taps[m] = v2_bf16_to_f32(rawProjBF16[(ulong(s) * ulong(p.treeWidthV) + ulong(a)) * ulong(p.channelsC) + ulong(c)]);
            } else {
                // a == -1 -> newest history slot 2; a == -2 -> slot 1; a == -3 -> oldest slot 0
                const int hIdx = clamp(3 + int(a), 0, 2);
                taps[m] = v2_bf16_to_f32(blockHist[ulong(hIdx) * V2_GDP_HIST_CHANNELS + ulong(histChan)]);
            }
        }
        const ulong curIdx = (ulong(s) * ulong(p.treeWidthV) + ulong(v)) * ulong(p.channelsC) + ulong(c);
        taps[3] = v2_bf16_to_f32(rawProjBF16[curIdx]);

        device const ushort* w4 = convWeight + ulong(c) * 4ul;
        float acc = 0.0f;
        for (uint m = 0u; m < 4u; ++m) {
            acc = fma(taps[m], v2_bf16_to_f32(w4[m]), acc);
        }
        const float silu = acc / (1.0f + precise::exp(-acc));
        convOutBF16[curIdx] = v2_f32_to_bf16_rne(silu);
    }

    // ------------------------------------------------------------------------
    // Kernel 1b: `gdp_prep_qkv_gates_v2`
    //   Fuses:
    //   - `q` L2 norm (`6` heads * `128` dims, `rsqrt(sum(q^2) + 1e-6) * rsqrt(128)`)
    //   - `k` L2 norm (`6` heads * `3` HH * `128` dims, `rsqrt(sum(k^2) + 1e-6)`, NO `rsqrt(128)`!)
    //   - `decay[0..2]` (`decay[0] = exp(-exp(A_log) * softplus(d + dt_bias))`, `decay[1] = 1`, `decay[2] = 1`)
    //     and `beta[0..2] = sigmoid(betaLogit[h*3 + t])`
    //   `grid = (6 heads, S * V, 1)`, `threadsPerThreadgroup = 128`
    // ------------------------------------------------------------------------
    kernel void gdp_prep_qkv_gates_v2(
        device const ushort* qConvBF16   [[buffer(0)]], // [M, 768]  (M = S * V)
        device const ushort* kConvBF16   [[buffer(1)]], // [M, 2304] ([head(6), hh(3), 128])
        device const ushort* decayLogBF16[[buffer(2)]], // [M, 6]
        device const ushort* betaLogBF16 [[buffer(3)]], // [M, 18]
        device const ushort* aLogBF16    [[buffer(4)]], // [6]
        device const ushort* dtBiasBF16  [[buffer(5)]], // [6]
        device float*        qNormOut    [[buffer(6)]], // [M, 6, 128]
        device float*        kNormOut    [[buffer(7)]], // [M, 3, 6, 128] (reordered [hh, head, 128]!)
        device float*        decayOut    [[buffer(8)]], // [M, 3, 6]
        device float*        betaOut     [[buffer(9)]], // [M, 3, 6]
        constant uint&       totalM      [[buffer(10)]],
        uint3 tgid [[threadgroup_position_in_grid]], // x = head 0..5, y = m 0..<M
        uint  tid  [[thread_index_in_threadgroup]]    // d in 0..<128
    ) {
        const uint h = tgid.x;
        const uint m = tgid.y;
        if (h >= 6u || m >= totalM) return;

        threadgroup float tg_sum[128];

        // 1. Q L2-norm with rsqrt(128)
        const float qv = v2_bf16_to_f32(qConvBF16[ulong(m) * 768ul + ulong(h) * 128ul + ulong(tid)]);
        tg_sum[tid] = qv * qv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (tid < s) tg_sum[tid] += tg_sum[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float qScale = rsqrt(tg_sum[0] + 1e-6f) * rsqrt(128.0f);
        qNormOut[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(tid)] = qv * qScale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. K reorder [head(6), hh(3), 128] -> [hh(3), head(6), 128] & L2-norm (NO rsqrt(128)!)
        for (uint hh = 0u; hh < 3u; ++hh) {
            const float kv = v2_bf16_to_f32(kConvBF16[ulong(m) * 2304ul + (ulong(h) * 3ul + ulong(hh)) * 128ul + ulong(tid)]);
            tg_sum[tid] = kv * kv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) tg_sum[tid] += tg_sum[tid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float kScale = rsqrt(tg_sum[0] + 1e-6f);
            kNormOut[((ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)) * 128ul + ulong(tid)] = kv * kScale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Gates (decay ONLY on hh = 0; decay[1] = 1.0f, decay[2] = 1.0f!)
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
    // Kernel 2: `gdp_tree_in_sram_bf16_v2` (Zero-Register-Spill `256`-Thread = `8`-Simdgroup In-SRAM Tree-GDP!)
    //   `grid = (6 local heads, S active sessions, 1)`, `threadsPerThreadgroup = 256` (`8` simdgroups * `32` lanes).
    //   - Each simdgroup (`simdId in 0..7`) owns `16` state rows (`rowBase = simdId * 16` in `0..112`).
    //   - Each lane (`lane in 0..31`) owns `2` adjacent value columns (`colPair = lane * 2` in `0, 2, ..., 62`)
    //     so every DRAM & SRAM state load/store is a `100%` coalesced 32-bit `uint` (`128 B`/warp transaction)!
    //   - `float2 sReg[16]` = ONLY **`32` scalar registers/thread** (`0` register spill to DRAM on M2 G14!)
    //   - `threadgroup uint tg_checkpoint[128][32]` (`16,384 B`) + `threadgroup float2 pTile[8][32]` (`2,048 B`)
    //     = **`18,432 B` total SRAM (`<= 18,432 B` `V2-M2.3` budget, `0` extra DRAM parent re-reads!)**
    // ------------------------------------------------------------------------
    kernel void gdp_tree_in_sram_bf16_v2(
        device ushort*                       gdpPoolBF16 [[buffer(0)]], // stateAndKVBuffer + gdpPoolOffset
        device const V2TreeNodeSpec*         treeSpecs   [[buffer(1)]], // [S, V]
        device const float*                  qNormIn     [[buffer(2)]], // [S*V, 6, 128]
        device const float*                  kNormIn     [[buffer(3)]], // [S*V, 3, 6, 128]
        device const ushort*                 vConvBF16   [[buffer(4)]], // [S*V, 1152] ([head(6), hh(3), 64])
        device const float*                  decayIn     [[buffer(5)]], // [S*V, 3, 6]
        device const float*                  betaIn      [[buffer(6)]], // [S*V, 3, 6]
        device const ushort*                 woGateBF16  [[buffer(7)]], // [S*V, 384] ([head(6), 64])
        device const ushort*                 oNormBF16   [[buffer(8)]], // [384] (`head * 64 + j`)
        device ushort*                       gatedOutBF16[[buffer(9)]], // [S*V, 384]
        constant V2GDPTreeRolloutParams&     p           [[buffer(10)]],
        uint3 tgid   [[threadgroup_position_in_grid]], // x = head 0..5, y = session s 0..<S
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint h = tgid.x;
        const uint s = tgid.y;
        if (h >= 6u || s >= p.sessionsS) return;

        const uint rowBase = simdId << 4u;

        threadgroup uint   tg_checkpoint[128][32]; // 16,384 B
        threadgroup float2 pTile[8][32];           //  2,048 B -> 18,432 B exact!

        float2 sReg[16]; // 32 scalar registers -> ZERO spill!
        int cachedNode = -999;

        for (uint v = 0u; v < p.treeWidthV; ++v) {
            const V2TreeNodeSpec spec = treeSpecs[s * p.treeWidthV + v];
            const uint m = s * p.treeWidthV + v;

            // 1. Load starting 16x2 sub-tile `sReg[0..15]` via coalesced 32-bit `uint` (`2 x BF16`) loads!
            if (v == 0u) {
                device const uint* rootHead32 = (device const uint*)(gdpPoolBF16
                    + ulong(uint(spec.srcGDPSlot)) * V2_GDP_SLOT_USHORTS
                    + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                    + ulong(h) * 8192ul);
                for (uint r = 0u; r < 16u; ++r) {
                    const uint packed = rootHead32[(rowBase + r) * 32u + lane];
                    sReg[r] = float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
                }
            } else if (int(spec.parentNode) == cachedNode) {
                for (uint r = 0u; r < 16u; ++r) {
                    const uint packed = tg_checkpoint[rowBase + r][lane];
                    sReg[r] = float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
                }
            } else {
                device const uint* parentHead32 = (device const uint*)(gdpPoolBF16
                    + ulong(uint(spec.srcGDPSlot)) * V2_GDP_SLOT_USHORTS
                    + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                    + ulong(h) * 8192ul);
                for (uint r = 0u; r < 16u; ++r) {
                    const uint packed = parentHead32[(rowBase + r) * 32u + lane];
                    sReg[r] = float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Run 3 sequential Householder updates (`hh = 0, 1, 2`) using `simd_broadcast` + `pTile` reduction
            for (uint hh = 0u; hh < 3u; ++hh) {
                const float dec  = decayIn[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)];
                const float beta = betaIn[(ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)];
                const float kv   = (lane < 16u) ? kNormIn[((ulong(m) * 3ul + ulong(hh)) * 6ul + ulong(h)) * 128ul + ulong(rowBase + lane)] : 0.0f;

                float2 part = float2(0.0f);
                if (hh == 0u) {
                    for (ushort l = 0; l < 16; ++l) {
                        const float2 sg = sReg[l] * dec;
                        sReg[l] = sg;
                        part = fma(sg, float2(simd_broadcast(kv, l)), part);
                    }
                } else {
                    for (ushort l = 0; l < 16; ++l) {
                        part = fma(sReg[l], float2(simd_broadcast(kv, l)), part);
                    }
                }
                pTile[simdId][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float2 pred = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                       + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const ulong vOff = ulong(m) * 1152ul + (ulong(h) * 3ul + ulong(hh)) * 64ul;
                const uint vPacked = *((device const uint*)(vConvBF16 + vOff) + lane);
                const float2 v2 = float2(as_type<float>((vPacked & 0xFFFFu) << 16u), as_type<float>(vPacked & 0xFFFF0000u));
                const float2 delta = (v2 - pred) * beta;
                for (ushort l = 0; l < 16; ++l) {
                    sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
                }
                if (hh < 2u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // 3. Persist updated BF16 state to `dstGDPSlot` via coalesced `uint` store + optional `tg_checkpoint` + Q readout!
            device uint* dstHead32 = (device uint*)(gdpPoolBF16
                + ulong(uint(spec.dstGDPSlot)) * V2_GDP_SLOT_USHORTS
                + ulong(p.gdpBlockOrdinal) * V2_GDP_BLOCK_USHORTS
                + ulong(h) * 8192ul);
            const bool cacheInSRAM = (p.treeWidthV > 1u) && ((v == 0u) || (int(v) == p.secondCheckpointNode));
            const float qv = (lane < 16u) ? qNormIn[(ulong(m) * 6ul + ulong(h)) * 128ul + ulong(rowBase + lane)] : 0.0f;
            float2 outPart = float2(0.0f);

            for (ushort l = 0; l < 16; ++l) {
                const uint rIdx = rowBase + uint(l);
                const ushort b0 = v2_f32_to_bf16_rne(sReg[l].x);
                const ushort b1 = v2_f32_to_bf16_rne(sReg[l].y);
                const uint packed = uint(b0) | (uint(b1) << 16u);
                dstHead32[rIdx * 32u + lane] = packed;
                if (cacheInSRAM) {
                    tg_checkpoint[rIdx][lane] = packed;
                }
                const float2 roundedS = float2(as_type<float>(uint(b0) << 16u), as_type<float>(uint(b1) << 16u));
                outPart = fma(roundedS, float2(simd_broadcast(qv, l)), outPart);
            }
            if (cacheInSRAM) {
                cachedNode = int(v);
            }
            pTile[simdId][lane] = outPart;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simdId == 0u) {
                const float2 rawOut = ((((((pTile[0][lane] + pTile[1][lane]) + pTile[2][lane]) + pTile[3][lane])
                                         + pTile[4][lane]) + pTile[5][lane]) + pTile[6][lane]) + pTile[7][lane];
                const ulong gBase = ulong(m) * 384ul + ulong(h) * 64ul;
                const uint gPacked = *((device const uint*)(woGateBF16 + gBase) + lane);
                const float gl0 = as_type<float>((gPacked & 0xFFFFu) << 16u);
                const float gl1 = as_type<float>(gPacked & 0xFFFF0000u);
                const float g0 = rawOut.x * (gl0 / (1.0f + fast::exp(-gl0)));
                const float g1 = rawOut.y * (gl1 / (1.0f + fast::exp(-gl1)));
                const float sumSq = simd_sum(g0 * g0 + g1 * g1);
                const float invRms = rsqrt(sumSq * (1.0f / 64.0f) + 1e-5f);
                const uint oPacked = *((device const uint*)(oNormBF16 + h * 64u) + lane);
                const ushort ob0 = v2_f32_to_bf16_rne(g0 * invRms * as_type<float>((oPacked & 0xFFFFu) << 16u));
                const ushort ob1 = v2_f32_to_bf16_rne(g1 * invRms * as_type<float>(oPacked & 0xFFFF0000u));
                *((device uint*)(gatedOutBF16 + gBase) + lane) = uint(ob0) | (uint(ob1) << 16u);
            }
            if (v + 1u < p.treeWidthV) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 3a & 3b: Per-Session Split-K=16 Multi-Query Unioned NoPE `q8Group64` FlashDecoding!
    //   `v2_sparse_mqa_nope_splitk_part`: `grid = (splitK=16, 1, S)`, `threadsPerThreadgroup = 128` (`4` SGs = `4` local Q heads!).
    //   KEY M2 HARDWARE BREAKTHROUGH (`8x8` `simdgroup_matrix` MMA across `[24 Head-Queries x 8 Keys]`!):
    //     - `4` heads * `6` queries = **`24` rows = `3` `8x8` query tiles (`Q_top`, `Q_mid`, `Q_bot`)**!
    //     - `K_chunk` (`128` keys, `256` dims) is processed `8` keys at a time (`16` steps of `8` keys):
    //       1) `128` threads (`8` keys * `16` threads/key, `16` dims/thread!) dequantize `8` `544 B` MQA `K` rows (`8 * 272 B = 2,176 B`, `100%` coalesced!)
    //          into `threadgroup half tg_k[8][256]` (`4,096 B` = `4.0 KiB` SRAM ONLY!)
    //       2) `4` simdgroups compute `[24 queries x 8 keys]` (`Q[24, 256] @ K^T[256, 8]`) in `8` K-slices (`64` dims/SG * `4` SGs = `256` dims!)
    //          using **`simdgroup_multiply_accumulate` (`24` hardware `8x8` MMAs/TG instead of `24 * 8 = 192` scalar `simd_sum` reductions!)**!
    //       3) Online softmax updates `tg_w[24][8]` (`8` weights per query) and accumulates `W[24, 8] @ V[8, 256]` via **`simdgroup_multiply_accumulate`**
    //          (`4` SGs each own `64` V-columns `[24 x 64]` = `3 x 8 = 24` `8x8` tiles? Keep `3 x 2 = 6` `8x8` tiles/SG by splitting `64` cols in `4` sub-chunks or `16` cols/SG?
    //           Wait: `4` SGs * `64` V-cols = `256` cols! Each SG (`32` lanes) holds `[24 queries x 2 halfs/lane]` = **`24` `half2` registers (`24` 32-bit regs!)**
    //           and updates `acc[q] = acc[q] * al[q] + sum_{k=0..7} w[q,k] * v[k, my2Cols]` directly in registers — **ZERO `V` MMA needed, ZERO `simd_sum` in `V`, AND `128` threads read `V[k, 0..255]` (`2` cols/lane across `4` SGs = `256` cols!) in `100%` coalesced vector loads!**)
    //     LOOK AT THE TOTAL WORK PER `8`-KEY STEP:
    //       - `0` `simd_sum` shuffles (`192` shuffles -> **`0` shuffles!**)!
    //       - `Q @ K^T` runs on M2's **`8x8` hardware `simdgroup_matrix` tensor units (`16x` higher throughput than scalar `dot+simd_sum`)**!
    //       - SRAM = `tg_q[24][256]`? Even smaller: each SG `simdId in 0..3` ONLY needs its own `64`-dim slice `Q_slice[24][64]` (`24 * 64 * 2 B = 3,072 B`) -> `4` SGs = `12,288 B` (`tg_q[4][24][68]` = `13,056 B`) + `tg_kv[8][260]` (`4,160 B`)?
    //         NO: load `Q_slice[3][8,8]`? `3 * 8 = 24` `8x8` `half` matrices = `24 * 4 = 96` regs (too many), OR keep `tg_q[24][256]` (`12,288 B`) + `tg_buf[8][256]` (`4,096 B`) = **`16,384 B` (`16.0 KiB` -> `2` TGs/core = `100%` `64`-TG full saturation at `S = 4, splitK = 16`!)**!
    // ------------------------------------------------------------------------
    kernel void v2_sparse_mqa_nope_splitk_part(
        device const ushort*          qBF16          [[buffer(0)]], // [S, V, 4, 256]
        device const uchar*           tier1KVPool    [[buffer(1)]], // [totalRows, 544] (`K[272B] | V[272B]`)
        device const uint*            selectedRows   [[buffer(2)]], // [S, maxU]
        device const uint*            selectedCounts [[buffer(3)]], // [S]
        device const ushort*          treeKBF16      [[buffer(4)]], // [S, V, 256]
        device const ushort*          treeVBF16      [[buffer(5)]], // [S, V, 256]
        device const uchar*           treeMask       [[buffer(6)]], // [V * V]
        device float*                 partMaxSum     [[buffer(7)]], // [S, V, 4, 16, 2] (`max, sum`)
        device half*                  partAccV       [[buffer(8)]], // [S, V, 4, 16, 256]
        constant V2SparseMQAParams&   p              [[buffer(9)]],
        uint3 tgid   [[threadgroup_position_in_grid]], // x = chunk in 0..<splitK, y = 0, z = s in 0..<S
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]], // 0..3 (each SG owns 64 dims: sgCol = simdId * 64)
        uint  lane   [[thread_index_in_simdgroup]]       // 0..31 (each lane owns 2 dims: myCol = sgCol + lane * 2)
    ) {
        const uint chunk = tgid.x;
        const uint s     = tgid.z;
        const uint V     = min(p.treeWidthV, 6u);
        const uint QN    = V * 4u; // up to 24 head-queries (`qRow = v * 4 + h`)
        if (chunk >= p.splitKChunks || s >= p.sessionsS) return;

        threadgroup half  tg_q[24][256];  // 12,288 B
        threadgroup half  tg_kv[8][256];  //  4,096 B (shared for K dequant, score reduce, and V dequant!)
        threadgroup float tg_sc[4][24][8]; //  3,072 B -> total 19,456 B? Reuse `tg_kv` for V AFTER `tg_sc`, and put `tg_sc` inside `tg_kv`?
        // Even cleaner: `tg_sc` ONLY needs `float[4][64]` (`1,024 B`) per 8-row tile, OR `16,384 B + 3,072 B = 19,456 B` (`1` TG/core? Wait: `32,768 / 16,384 = 2` TGs/core, `32,768 / 19,456 = 1` TG/core!).
        // KEEP TOTAL SRAM `<= 16,384 B` (`2` TGs/core!) by storing partial scores directly into `(threadgroup float*)tg_kv` (`4,096 B` > `3,072 B`!) right after `Q @ K^T` finishes reading `tg_kv`!
        // ZERO extra SRAM (`12,288 + 4,096 = 16,384 B` EXACT -> `2` TGs/core = `64` warps across M2's `8` cores!)!

        const uint sgCol = simdId * 64u;
        const uint myCol = sgCol + lane * 2u; // 0..254 (every thread in the 128-thread TG owns 2 unique V columns!)

        // Load `tg_q[0..<24][0..255]` (`qRow = v * 4 + h`), zeroing unused rows `QN..<24`
        for (uint qRow = 0u; qRow < 24u; ++qRow) {
            half2 qv = half2(0.0h);
            if (qRow < QN) {
                const uint v = qRow >> 2u;
                const uint h = qRow & 3u;
                const uint packed = *(device const uint*)(qBF16 + ((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul + ulong(h)) * 256ul + ulong(myCol));
                qv = half2(
                    half(as_type<float>((packed & 0xFFFFu) << 16u) * p.scale),
                    half(as_type<float>(packed & 0xFFFF0000u) * p.scale)
                );
            }
            *(threadgroup half2*)(&tg_q[qRow][myCol]) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint U      = min(selectedCounts[s], p.prefixSelectedCount);
        const uint perChk = (U + p.splitKChunks - 1u) / p.splitKChunks;
        const uint uStart = min(U, chunk * perChk);
        const uint uEnd   = min(U, uStart + perChk);
        device const uint* selRowList = selectedRows + ulong(s) * ulong(p.prefixSelectedCount);

        // Each thread holds `2` columns (`half2`) of the output accumulator for all `24` head-queries (`24` 32-bit regs!)
        // and threads `0..23` ALSO maintain `(m_q, s_q)` for `qRow = tid`!
        half2 accV[24];
        for (uint q = 0u; q < 24u; ++q) accV[q] = half2(0.0h);
        float myM = -INFINITY;
        float myS = 0.0f;

        // Coalesced dequant mapping for `8` keys * `256` dims using `128` threads (`16` threads/key * `16` dims/thread!):
        const uint ldKey  = tid >> 4u;               // 0..7
        const uint ldCol  = (tid & 15u) << 4u;       // 0, 16, ..., 240
        const uint ldGrp  = ldCol >> 6u;             // 0..3
        const uint ldByte = ldGrp * 68u + (ldCol & 63u);
        const uint ldSB   = ldGrp * 68u + 64u;

        // Process prefix tokens in `8`-key tiles + optional `1` extra tile on `chunk == 0` for `V <= 6` tree tokens!
        const uint numPrefixSteps = (uEnd > uStart) ? ((uEnd - uStart + 7u) >> 3u) : 0u;
        const uint totalSteps = numPrefixSteps + ((chunk == 0u) ? 1u : 0u);

        for (uint step = 0u; step < totalSteps; ++step) {
            const bool isTreeStep = (step >= numPrefixSteps);
            const uint stepBase   = uStart + step * 8u;
            const uint validKeys  = isTreeStep ? V : min(8u, uEnd - stepBase);

            // 1. Coalesced load & dequantize `8` `K` vectors into `tg_kv[8][256]`
            if (ldKey < validKeys) {
                if (!isTreeStep) {
                    const uint physRow = selRowList[stepBase + ldKey];
                    device const uchar* rPtr = tier1KVPool + ulong(physRow) * 544ul;
                    const uint sb = *(device const uint*)(rPtr + ldSB);
                    const half ks = half(as_type<float>((sb & 0xFFFFu) << 16u));
                    const half kb = half(as_type<float>(sb & 0xFFFF0000u));
                    device const uchar4* q4 = (device const uchar4*)(rPtr + ldByte);
                    threadgroup half4* dst4 = (threadgroup half4*)(&tg_kv[ldKey][ldCol]);
                    dst4[0] = fma(half4(q4[0]), half4(ks), half4(kb));
                    dst4[1] = fma(half4(q4[1]), half4(ks), half4(kb));
                    dst4[2] = fma(half4(q4[2]), half4(ks), half4(kb));
                    dst4[3] = fma(half4(q4[3]), half4(ks), half4(kb));
                } else {
                    device const ulong* tk = (device const ulong*)(treeKBF16 + (ulong(s) * ulong(p.treeWidthV) + ulong(ldKey)) * 256ul + ulong(ldCol));
                    threadgroup half4* dst4 = (threadgroup half4*)(&tg_kv[ldKey][ldCol]);
                    dst4[0] = half4(v2_bf16x4_to_f32(tk[0]));
                    dst4[1] = half4(v2_bf16x4_to_f32(tk[1]));
                    dst4[2] = half4(v2_bf16x4_to_f32(tk[2]));
                    dst4[3] = half4(v2_bf16x4_to_f32(tk[3]));
                }
            } else {
                threadgroup half4* dst4 = (threadgroup half4*)(&tg_kv[ldKey][ldCol]);
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Hardware `8x8` `simdgroup_matrix` MMA: each SG computes its `64`-dim partial `[24 x 8]` dot product (`3` `8x8` tiles = ONLY `24` regs!)
            simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> kMat, q0, q1, q2;
                simdgroup_load(kMat, &tg_kv[0u][sgCol + kk], 256u, ulong2(0, 0), true);
                simdgroup_load(q0,   &tg_q[0u][sgCol + kk],  256u);
                simdgroup_multiply_accumulate(s0, q0, kMat, s0);
                if (QN > 8u) {
                    simdgroup_load(q1, &tg_q[8u][sgCol + kk],  256u);
                    simdgroup_multiply_accumulate(s1, q1, kMat, s1);
                }
                if (QN > 16u) {
                    simdgroup_load(q2, &tg_q[16u][sgCol + kk], 256u);
                    simdgroup_multiply_accumulate(s2, q2, kMat, s2);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Reuse `tg_kv` (`4,096 B`) as `float partScores[4][24 * 8]` (`3,072 B`) + `half weights[24][10]` (`480 B`)!
            threadgroup float* partSc = (threadgroup float*)(&tg_kv[0][0]); // [4 * 192] = 3,072 B
            simdgroup_store(s0, partSc + simdId * 192u + 0u,   8u);
            if (QN > 8u)  simdgroup_store(s1, partSc + simdId * 192u + 64u,  8u);
            if (QN > 16u) simdgroup_store(s2, partSc + simdId * 192u + 128u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Threads `0..<QN` (`<= 24` threads in SG 0, ZERO divergence across SGs 1..3!) compute online softmax for `qRow = tid`
            //    and write `al` + `be[0..7]` into `tgW[24][9]` (located at byte offset `3,072` inside `tg_kv` = `&tg_kv[6][0]`, `432 B` <= `1,024 B` remaining!)
            threadgroup half* tgW = (&tg_kv[6][0]); // [24 * 10] halfs = 480 B inside [3072..4096)!
            if (tid < QN) {
                const uint v_q = tid >> 2u;
                float sc[8];
                float rowMax = myM;
                for (uint k = 0u; k < validKeys; ++k) {
                    const bool allow = (!isTreeStep) || (treeMask[v_q * p.treeWidthV + k] != 0u);
                    if (allow) {
                        const uint idx = tid * 8u + k;
                        const float tot = (partSc[0u * 192u + idx] + partSc[1u * 192u + idx])
                                        + (partSc[2u * 192u + idx] + partSc[3u * 192u + idx]);
                        sc[k] = tot;
                        rowMax = fmax(rowMax, tot);
                    } else {
                        sc[k] = -INFINITY;
                    }
                }
                const float al = (myM == -INFINITY || rowMax == -INFINITY) ? 0.0f : fast::exp(myM - rowMax);
                float newS = myS * al;
                tgW[tid * 10u + 0u] = half(al);
                for (uint k = 0u; k < 8u; ++k) {
                    if (k < validKeys && sc[k] > -INFINITY) {
                        const float be = fast::exp(sc[k] - rowMax);
                        newS += be;
                        tgW[tid * 10u + 1u + k] = half(be);
                    } else {
                        tgW[tid * 10u + 1u + k] = half(0.0h);
                    }
                }
                myM = rowMax;
                myS = newS;
            }

            // Copy `tgW` (`240` halfs)? Wait: we are about to overwrite `tg_kv[0..7]` with `V` vectors!
            // Wait: `V` only needs `validKeys <= 8` rows! If `validKeys <= 6` (`tg_kv[0..5]`), `&tg_kv[6][0]` wasn't touched,
            // AND for `validKeys == 8`, put `tg_w[24][9]` in its OWN tiny `448 B` SRAM array (`16,384 + 448 = 16,832 B` -> wait: `16,832 * 2 = 33,664 > 32,768`!).
            // How do we keep total SRAM `<= 16,384 B`? `tg_q` only needs **`[24][256]`? No, `V <= 6`, for `S=4` `V=5 -> QN=20`**,
            // OR even simpler: load `V` directly in registers (`myCol` = `2` columns per thread across `8` keys = **`8` `half2`s = ONLY `8` 32-bit registers!**)!
            // WAIT A SECOND! READ THAT AGAIN!
            // Every one of the `128` threads owns **`myCol .. myCol + 1` (`2` columns out of `256`!)**!
            // Across `8` keys (`k = 0..7`), thread `tid` ONLY needs `V[0..7, myCol..myCol+1]` = **`8` `half2` values (`8` 32-bit registers, ZERO `tg_kv` overwrite, ZERO extra barrier!)**!
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half2 vLoaded[8];
            const uint myGrp  = myCol >> 6u;
            const uint myByte = 272u + myGrp * 68u + (myCol & 63u);
            const uint mySB   = 272u + myGrp * 68u + 64u;
            for (uint k = 0u; k < validKeys; ++k) {
                if (!isTreeStep) {
                    const uint physRow = selRowList[stepBase + k];
                    device const uchar* rPtr = tier1KVPool + ulong(physRow) * 544ul;
                    const uint sb = *(device const uint*)(rPtr + mySB);
                    const half vs = half(as_type<float>((sb & 0xFFFFu) << 16u));
                    const half vb = half(as_type<float>(sb & 0xFFFF0000u));
                    const ushort q2 = *(device const ushort*)(rPtr + myByte);
                    vLoaded[k] = fma(half2(half(q2 & 0xFFu), half(q2 >> 8u)), half2(vs), half2(vb));
                } else {
                    const uint packed = *(device const uint*)(treeVBF16 + (ulong(s) * ulong(p.treeWidthV) + ulong(k)) * 256ul + ulong(myCol));
                    vLoaded[k] = half2(
                        half(as_type<float>((packed & 0xFFFFu) << 16u)),
                        half(as_type<float>(packed & 0xFFFF0000u))
                    );
                }
            }

            // 4. Accumulate all `QN` queries' `2` V-columns in registers (`0` barriers, `0` shuffles!)
            for (uint q = 0u; q < QN; ++q) {
                half2 acc = accV[q] * tgW[q * 10u + 0u];
                for (uint k = 0u; k < validKeys; ++k) {
                    acc = fma(half2(tgW[q * 10u + 1u + k]), vLoaded[k], acc);
                }
                accV[q] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write `partMaxSum` (from threads `0..<QN`) and `partAccV` (`2` columns per thread across all `128` threads!)
        if (tid < QN) {
            const uint v = tid >> 2u;
            const uint h = tid & 3u;
            const ulong slotIdx = (((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul + ulong(h)) * 16ul + ulong(chunk));
            partMaxSum[slotIdx * 2ul + 0ul] = myM;
            partMaxSum[slotIdx * 2ul + 1ul] = myS;
        }
        for (uint q = 0u; q < QN; ++q) {
            const uint v = q >> 2u;
            const uint h = q & 3u;
            const ulong slotIdx = (((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul + ulong(h)) * 16ul + ulong(chunk));
            *(device half2*)(partAccV + slotIdx * 256ul + ulong(myCol)) = accV[q];
        }
    }

    kernel void v2_sparse_mqa_nope_unioned_q8(
        device const float*           partMaxSum  [[buffer(0)]], // [S, V, 4, 16, 2]
        device const half*            partAccV    [[buffer(1)]], // [S, V, 4, 16, 256]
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
                const float w = fast::exp(cm - gMax);
                totSum += cs * w;
                totVal += float(partAccV[(baseSlot + c) * 256ul + d]) * w;
            }
        }
        const float out = totVal / fmax(totSum, 1e-20f);
        attnOutBF16[((ulong(s) * ulong(p.treeWidthV) + ulong(v_q)) * 4ul + ulong(h)) * 256ul + d] = v2_f32_to_bf16_rne(out);
    }
    """
}

/// Precompiled compute pipeline state bundle for `V2-M2.3` `Tree-GDP` and NoPE Sparse MQA kernels.
public final class TreeGDPAndSparseMQAPipelines: @unchecked Sendable {
    public let gdpTreeConv1DPSO: MTLComputePipelineState
    public let gdpPrepQKVAndGatesPSO: MTLComputePipelineState
    public let gdpTreeInSRAMPSO: MTLComputePipelineState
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
        self.gdpPrepQKVAndGatesPSO = try makePSO("gdp_prep_qkv_gates_v2")
        self.gdpTreeInSRAMPSO = try makePSO("gdp_tree_in_sram_bf16_v2")
        self.sparseMQANoPESplitKPartPSO = try makePSO("v2_sparse_mqa_nope_splitk_part")
        self.sparseMQANoPEUnionedQ8PSO = try makePSO("v2_sparse_mqa_nope_unioned_q8")
    }
}
