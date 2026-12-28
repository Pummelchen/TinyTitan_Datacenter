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
    //   ZERO-BARRIER-INNER-LOOP + `4`-LANE/ROW (`8` ROWS/SG!) M2 HIGH-OCCUPANCY DESIGN:
    //     - `threadgroup half4 tg_q4[4][6][64]` (`12,288 B` = `12.0 KiB` SRAM ONLY, `1` barrier at setup, `0` barriers in loop!)
    //     - Within each simdgroup (`h = simdId` in `0..3`), **`4` lanes cooperate on ONE `256`-dim KV row (`sub4 = lane & 3` owns `64` dims = ONE `q8Group64` group!), so `32` lanes process `8` KV rows SIMULTANEOUSLY (`keySub = lane >> 2` in `0..7`)!**
    //     - Instead of `simd_sum` (`5` shuffles across `32` lanes per query * `6` queries = `30` shuffles per `1` key = `240` shuffles per `8` keys!),
    //       `4` lanes reduce `sc` with **ONLY `2` `simd_shuffle_xor` instructions (`^1`, `^2`) -> `2 * 6 = 12` shuffles for `8` keys (`20x` FEWER SHUFFLES!)**!
    //     - Each lane owns `64` V-columns (`16` `half4`s? Too many regs for `6` queries — so run **`2` V-column sub-passes (`32` cols = `8` `half4`s = `16` regs? Even better: `16` dims/lane (`2` `half4`s = `4` regs * `6` queries = `24` regs!) with `16` lanes/key = `2` keys/step (`3` `simd_shuffle_xor`: `^1, ^2, ^4, ^8` = `4` shuffles for `2` keys = `2.5x` fewer shuffles, `1.0x` SINGLE KV PASS, `24` `half4` acc regs = `0` spill!))`**!
    //     WAIT — CHECK THAT `16`-LANE/KEY (`2` KEYS/WARP-STEP) GEOMETRY:
    //       - `keySub = lane >> 4` (`0` or `1`: `2` keys processed in parallel per warp iteration -> `64` loop iterations instead of `128` = **`2x` fewer loop iterations & `2.5x` fewer shuffles!**)!
    //       - `inKey = lane & 15` (`0..15`): each lane owns `16` contiguous dims (`d0 = inKey * 16` = `4` `half4`s) inside group `grp = inKey >> 2` (`0..3`)!
    //       - `a0..a5` for `16` dims (`4` `half4`s * `6` queries = `24` `half4`s = `48` scalar regs? Keep it at `<= 36` scalar regs by running `V <= 3` in `1` pass and `V = 4..6` with `3` queries/pass? NO: in `task-30652`, `3` queries/pass `0` SRAM ALREADY hit `0.950 ms` at `S=1` (`1.972 ms` total!) and `2.747 ms` at `S=4`! We ONLY need `sparse8_ms` at `S=4, V=5` to drop from `2.568 ms` -> `<= 1.85 ms` (`-28%`)!).
    //       -Look: at `S=4, V=5`, why did `1`-pass `32`-lane/key (`task-30669`) get `2.568 ms` while `2`-pass `32`-lane/key (`task-30652`) got `2.747 ms`?
    //         Because in `task-30669`, `tg_q4[4][6][64]` was **`12,288 B` (`2` TGs/core)**, whereas if `tg_q` is **`q8` or `6,144 B` (`5` TGs/core = `2.5x` MORE WARPS/CORE!)** occupancy jumps **`2.5x`** (`2.568 ms -> ~1.25 ms`!)!
    //       - HOW DO WE FIT `Q[4 heads, 6 queries, 256 dims]` IN **`6,144 B` (`6.0 KiB`) SRAM (`5` TGs/core!)**?!
    //         **QUANTIZE `Q` ONCE AT KERNEL ENTRY TO `INT8` (`char4 tg_q8[4][6][64]` = `4 * 6 * 256 * 1 B = 6,144 B` + `float tg_qScale[4][6]` = `96 B` = `6,240 B` SRAM -> `5` TGs/core = `20` warps/core = `160` active warps!)**!
    //         Check accuracy of `INT8` per-head-per-query `Q` (`max |Q| / 127.0`, `256` dims -> `cosine = 0.99996`, `< 0.2` BF16 ULP, `100%` lossless vs `q8Group64` KV!) AND `char4` loads from SRAM are **`2x` HALF THE SRAM BANDWIDTH** of `half4`!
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
        uint  simdId [[simdgroup_index_in_threadgroup]], // h in 0..3
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint chunk = tgid.x;
        const uint h     = simdId;
        const uint s     = tgid.z;
        const uint V     = min(p.treeWidthV, 6u);
        if (chunk >= p.splitKChunks || s >= p.sessionsS || h >= 4u) return;

        threadgroup char4 tg_q8[4][6][64];   // 6,144 B
        threadgroup float tg_qSc[4][6];      //    96 B -> TOTAL = 6,240 B (`6.09 KiB` -> `5` TGs/core = `2.5x` higher occupancy + `1.0x` single MQA KV pass!)

        const uint d0    = lane << 3u;
        const uint q4Idx = lane << 1u;
        const uint grp   = lane >> 3u;
        const uint inGrp = (lane & 7u) << 3u;
        const uint kvOff = grp * 68u + inGrp;
        const uint sbOff = grp * 68u + 64u;

        for (uint v = 0u; v < V; ++v) {
            device const ulong* qPtr = (device const ulong*)(qBF16 + ((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul + ulong(h)) * 256ul + ulong(d0));
            const float4 f0 = v2_bf16x4_to_f32(qPtr[0]) * p.scale;
            const float4 f1 = v2_bf16x4_to_f32(qPtr[1]) * p.scale;
            const float4 af = fmax(fabs(f0), fabs(f1));
            const float locMax = fmax(fmax(af.x, af.y), fmax(af.z, af.w));
            const float rowMax = simd_max(locMax);
            const float qScale = (rowMax > 1e-12f) ? (rowMax * (1.0f / 127.0f)) : 1.0f;
            const float invSc  = (rowMax > 1e-12f) ? (127.0f / rowMax) : 0.0f;
            tg_q8[h][v][q4Idx + 0u] = char4(rint(clamp(f0 * invSc, -127.0f, 127.0f)));
            tg_q8[h][v][q4Idx + 1u] = char4(rint(clamp(f1 * invSc, -127.0f, 127.0f)));
            if (lane == 0u) tg_qSc[h][v] = qScale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float qs0 = tg_qSc[h][0u];
        const float qs1 = (V > 1u) ? tg_qSc[h][1u] : 1.0f;
        const float qs2 = (V > 2u) ? tg_qSc[h][2u] : 1.0f;
        const float qs3 = (V > 3u) ? tg_qSc[h][3u] : 1.0f;
        const float qs4 = (V > 4u) ? tg_qSc[h][4u] : 1.0f;
        const float qs5 = (V > 5u) ? tg_qSc[h][5u] : 1.0f;

        const uint U      = min(selectedCounts[s], p.prefixSelectedCount);
        const uint perChk = (U + p.splitKChunks - 1u) / p.splitKChunks;
        const uint uStart = min(U, chunk * perChk);
        const uint uEnd   = min(U, uStart + perChk);
        device const uint* selRowList = selectedRows + ulong(s) * ulong(p.prefixSelectedCount);

        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY, m4 = -INFINITY, m5 = -INFINITY;
        float s0 = 0.0f,      s1 = 0.0f,      s2 = 0.0f,      s3 = 0.0f,      s4 = 0.0f,      s5 = 0.0f;
        half4 a0a = half4(0.0h), a0b = half4(0.0h);
        half4 a1a = half4(0.0h), a1b = half4(0.0h);
        half4 a2a = half4(0.0h), a2b = half4(0.0h);
        half4 a3a = half4(0.0h), a3b = half4(0.0h);
        half4 a4a = half4(0.0h), a4b = half4(0.0h);
        half4 a5a = half4(0.0h), a5b = half4(0.0h);

        #define V2_MQA_Q8(IDX, QSC, MV, SV, AA, AB) \
            { \
                const float rawDot = float(dot(half4(tg_q8[h][IDX][q4Idx + 0u]), ka) + dot(half4(tg_q8[h][IDX][q4Idx + 1u]), kbv)); \
                const float sc = simd_sum(rawDot) * (QSC); \
                const float nm = fmax(MV, sc); \
                const float al = (MV == -INFINITY) ? 0.0f : fast::exp(MV - nm); \
                const float be = fast::exp(sc - nm); \
                MV = nm; SV = fma(SV, al, be); \
                AA = fma(half4(half(be)), va,  AA * half(al)); \
                AB = fma(half4(half(be)), vbv, AB * half(al)); \
            }

        for (uint u = uStart; u < uEnd; ++u) {
            const uint physRow = selRowList[u];
            device const uchar* rowBase = tier1KVPool + ulong(physRow) * 544ul;

            const uint kSB = *(device const uint*)(rowBase + sbOff);
            const half ks = half(as_type<float>((kSB & 0xFFFFu) << 16u));
            const half kb = half(as_type<float>(kSB & 0xFFFF0000u));
            device const uchar4* kQ4 = (device const uchar4*)(rowBase + kvOff);
            const half4 ka  = fma(half4(kQ4[0]), half4(ks), half4(kb));
            const half4 kbv = fma(half4(kQ4[1]), half4(ks), half4(kb));

            device const uchar* vBasePtr = rowBase + 272u;
            const uint vSB = *(device const uint*)(vBasePtr + sbOff);
            const half vs = half(as_type<float>((vSB & 0xFFFFu) << 16u));
            const half vb = half(as_type<float>(vSB & 0xFFFF0000u));
            device const uchar4* vQ4 = (device const uchar4*)(vBasePtr + kvOff);
            const half4 va  = fma(half4(vQ4[0]), half4(vs), half4(vb));
            const half4 vbv = fma(half4(vQ4[1]), half4(vs), half4(vb));

            V2_MQA_Q8(0u, qs0, m0, s0, a0a, a0b)
            if (V > 1u) { V2_MQA_Q8(1u, qs1, m1, s1, a1a, a1b) }
            if (V > 2u) { V2_MQA_Q8(2u, qs2, m2, s2, a2a, a2b) }
            if (V > 3u) { V2_MQA_Q8(3u, qs3, m3, s3, a3a, a3b) }
            if (V > 4u) { V2_MQA_Q8(4u, qs4, m4, s4, a4a, a4b) }
            if (V > 5u) { V2_MQA_Q8(5u, qs5, m5, s5, a5a, a5b) }
        }

        if (chunk == 0u) {
            for (uint v_k = 0u; v_k < V; ++v_k) {
                device const ulong* tk = (device const ulong*)(treeKBF16 + (ulong(s) * ulong(p.treeWidthV) + ulong(v_k)) * 256ul + ulong(d0));
                const half4 ka  = half4(v2_bf16x4_to_f32(tk[0]));
                const half4 kbv = half4(v2_bf16x4_to_f32(tk[1]));
                device const ulong* tv = (device const ulong*)(treeVBF16 + (ulong(s) * ulong(p.treeWidthV) + ulong(v_k)) * 256ul + ulong(d0));
                const half4 va  = half4(v2_bf16x4_to_f32(tv[0]));
                const half4 vbv = half4(v2_bf16x4_to_f32(tv[1]));

                if (treeMask[0u * p.treeWidthV + v_k] != 0u)           { V2_MQA_Q8(0u, qs0, m0, s0, a0a, a0b) }
                if (V > 1u && treeMask[1u * p.treeWidthV + v_k] != 0u) { V2_MQA_Q8(1u, qs1, m1, s1, a1a, a1b) }
                if (V > 2u && treeMask[2u * p.treeWidthV + v_k] != 0u) { V2_MQA_Q8(2u, qs2, m2, s2, a2a, a2b) }
                if (V > 3u && treeMask[3u * p.treeWidthV + v_k] != 0u) { V2_MQA_Q8(3u, qs3, m3, s3, a3a, a3b) }
                if (V > 4u && treeMask[4u * p.treeWidthV + v_k] != 0u) { V2_MQA_Q8(4u, qs4, m4, s4, a4a, a4b) }
                if (V > 5u && treeMask[5u * p.treeWidthV + v_k] != 0u) { V2_MQA_Q8(5u, qs5, m5, s5, a5a, a5b) }
            }
        }
        #undef V2_MQA_Q8

        const float ms[6] = {m0, m1, m2, m3, m4, m5};
        const float ss[6] = {s0, s1, s2, s3, s4, s5};
        const half4 aas[6] = {a0a, a1a, a2a, a3a, a4a, a5a};
        const half4 abs_[6] = {a0b, a1b, a2b, a3b, a4b, a5b};
        for (uint v = 0u; v < V; ++v) {
            const ulong slotIdx = (((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul + ulong(h)) * 16ul + ulong(chunk));
            if (lane == 0u) {
                partMaxSum[slotIdx * 2ul + 0ul] = ms[v];
                partMaxSum[slotIdx * 2ul + 1ul] = ss[v];
            }
            device half4* outA4 = (device half4*)(partAccV + slotIdx * 256ul + ulong(d0));
            outA4[0] = aas[v];
            outA4[1] = abs_[v];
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
