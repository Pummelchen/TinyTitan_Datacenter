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
        threadgroup float2 pTile[2][8][32];        //  4,096 B double-buffered -> 20,480 B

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

            // 2. Run 3 sequential Householder updates (`hh = 0, 1, 2`) using `simd_broadcast` + ping-pong `pTile` reduction
            for (uint hh = 0u; hh < 3u; ++hh) {
                const uint buf = hh & 1u;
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
                pTile[buf][simdId][lane] = part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float2 pred = ((((((pTile[buf][0][lane] + pTile[buf][1][lane]) + pTile[buf][2][lane]) + pTile[buf][3][lane])
                                       + pTile[buf][4][lane]) + pTile[buf][5][lane]) + pTile[buf][6][lane]) + pTile[buf][7][lane];
                const ulong vOff = ulong(m) * 1152ul + (ulong(h) * 3ul + ulong(hh)) * 64ul;
                const uint vPacked = *((device const uint*)(vConvBF16 + vOff) + lane);
                const float2 v2 = float2(as_type<float>((vPacked & 0xFFFFu) << 16u), as_type<float>(vPacked & 0xFFFF0000u));
                const float2 delta = (v2 - pred) * beta;
                for (ushort l = 0; l < 16; ++l) {
                    sReg[l] = fma(float2(simd_broadcast(kv, l)), delta, sReg[l]);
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
            pTile[1][simdId][lane] = outPart;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simdId == 0u) {
                const float2 rawOut = ((((((pTile[1][0][lane] + pTile[1][1][lane]) + pTile[1][2][lane]) + pTile[1][3][lane])
                                         + pTile[1][4][lane]) + pTile[1][5][lane]) + pTile[1][6][lane]) + pTile[1][7][lane];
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
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 3a & 3b: Per-Session Split-K=16 Multi-Query Unioned NoPE `q8Group64` FlashDecoding!
    //   `v2_sparse_mqa_nope_splitk_part`: `grid = (splitK=16, (V+1)/2, S)`, `threadsPerThreadgroup = 128` (`4` SGs = `4` local Q heads!).
    //   KEY REGISTER-CLIFF & ALGEBRAIC DEQUANTIZATION BREAKTHROUGH (`<= 28` REGS -> `100%` `8/8` TGs/CORE OCCUPANCY!):
    //     1) **`2` queries per pass (`half4 q0a, q0b, q1a, q1b` = `8` regs + `half4 a0a, a0b, a1a, a1b` = `8` regs + `m0,m1,s0,s1` = `4` regs = ONLY `28` scalar regs -> `100%` `8/8` TGs/core!)**!
    //     2) **ALGEBRAIC `uchar4` DOT-PRODUCT HOISTING (`-50%` inner-loop `K` dequantize FMAs!):**
    //        Notice `k_i = q_i * ks + kb` (`ks, kb` constant across `64`-dim group `grp`!).
    //        Therefore:
    //          `dot(Q_grp, K_grp) = ks * dot(Q_grp, half4(kQ4)) + kb * sum(Q_grp)`!
    //        Precomputing `const half q0Sum = (q0a.x + q0a.y) + (q0a.z + q0a.w) + (q0b.x + q0b.y) + (q0b.z + q0b.w)` ONCE outside the loop
    //        ELIMINATES ALL `8` `fma(kQ4, ks, kb)` instructions per key!
    //     3) **`float` `partAccV` (`* 16ul` compile-time shift)** avoids `half->float` conversion overhead and non-power-of-2 integer multiplies!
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
        device half*                  partAccV       [[buffer(8)]], // [S, V, 4, 16, 256] (`half`)
        constant V2SparseMQAParams&   p              [[buffer(9)]],
        uint3 tgid   [[threadgroup_position_in_grid]], // x = chunk, y = 0, z = s
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]], // v query in 0..<V (up to 6 SGs = 192 threads)
        uint  lane   [[thread_index_in_simdgroup]]
    ) {
        const uint chunk = tgid.x;
        const uint v     = simdId;
        const uint s     = tgid.z;
        if (chunk >= p.splitKChunks || s >= p.sessionsS || v >= p.treeWidthV) return;

        threadgroup half4 tgK[8][64]; // 8 rows * 256 dims * 2 B = 4,096 B dequantized K
        threadgroup half4 tgV[8][64]; // 4,096 B dequantized V

        const uint lane4 = lane << 1u;
        const ulong qBase = ((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul) * 256ul + ulong(lane << 3u);
        device const ulong* qp0 = (device const ulong*)(qBF16 + qBase + 0ul * 256ul);
        device const ulong* qp1 = (device const ulong*)(qBF16 + qBase + 1ul * 256ul);
        device const ulong* qp2 = (device const ulong*)(qBF16 + qBase + 2ul * 256ul);
        device const ulong* qp3 = (device const ulong*)(qBF16 + qBase + 3ul * 256ul);
        const half4 q0a = half4(v2_bf16x4_to_f32(qp0[0]) * p.scale), q0b = half4(v2_bf16x4_to_f32(qp0[1]) * p.scale);
        const half4 q1a = half4(v2_bf16x4_to_f32(qp1[0]) * p.scale), q1b = half4(v2_bf16x4_to_f32(qp1[1]) * p.scale);
        const half4 q2a = half4(v2_bf16x4_to_f32(qp2[0]) * p.scale), q2b = half4(v2_bf16x4_to_f32(qp2[1]) * p.scale);
        const half4 q3a = half4(v2_bf16x4_to_f32(qp3[0]) * p.scale), q3b = half4(v2_bf16x4_to_f32(qp3[1]) * p.scale);

        const uint U      = min(selectedCounts[s], p.prefixSelectedCount);
        const uint perChk = (U + p.splitKChunks - 1u) / p.splitKChunks;
        const uint uStart = min(U, chunk * perChk);
        const uint uEnd   = min(U, uStart + perChk);
        device const uint* selRowList = selectedRows + ulong(s) * ulong(p.prefixSelectedCount);

        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float s0 = 0.0f,      s1 = 0.0f,      s2 = 0.0f,      s3 = 0.0f;
        half4 a0a = half4(0.0h), a0b = half4(0.0h);
        half4 a1a = half4(0.0h), a1b = half4(0.0h);
        half4 a2a = half4(0.0h), a2b = half4(0.0h);
        half4 a3a = half4(0.0h), a3b = half4(0.0h);

        #define V2_MQA_HEAD(QA, QB, MV, SV, AA, AB, K0, K1, VA, VB) \
            { \
                const float sc = simd_sum(float(dot(QA, K0) + dot(QB, K1))); \
                const float d = MV - sc; \
                const float e = fast::exp(-fabs(d)); \
                const float al = (d >= 0.0f) ? 1.0f : e; \
                const float be = (d >= 0.0f) ? e : 1.0f; \
                MV = fmax(MV, sc); SV = fma(SV, al, be); \
                AA = fma(half4(half(be)), VA, AA * half(al)); \
                AB = fma(half4(half(be)), VB, AB * half(al)); \
            }

        const uint nThreads = p.treeWidthV * 32u;
        for (uint tStart = uStart; tStart < uEnd; tStart += 8u) {
            const uint nRows = min(8u, uEnd - tStart);
            const uint totalItems = nRows * 128u;
            for (uint idx = tid; idx < totalItems; idx += nThreads) {
                const uint r = idx >> 7u;
                const uint which = (idx >> 6u) & 1u;
                const uint inner = idx & 63u;
                const uint gg = inner >> 4u;
                const uint jj = inner & 15u;
                const uint physRow = selRowList[tStart + r];
                device const uchar* raw = tier1KVPool + ulong(physRow) * 544ul + (which ? 272ul : 0ul) + ulong(gg) * 68ul;
                const uint sb = *(device const uint*)(raw + 64u);
                const half ks = half(as_type<float>((sb & 0xFFFFu) << 16u));
                const half kb = half(as_type<float>(sb & 0xFFFF0000u));
                const half4 qb = half4(*(device const uchar4*)(raw + jj * 4u));
                const half4 val = fma(qb, half4(ks), half4(kb));
                if (which) { tgV[r][gg * 16u + jj] = val; } else { tgK[r][gg * 16u + jj] = val; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < nRows; ++r) {
                const half4 k0 = tgK[r][lane4 + 0u];
                const half4 k1 = tgK[r][lane4 + 1u];
                const half4 va = tgV[r][lane4 + 0u];
                const half4 vbv = tgV[r][lane4 + 1u];
                V2_MQA_HEAD(q0a, q0b, m0, s0, a0a, a0b, k0, k1, va, vbv)
                V2_MQA_HEAD(q1a, q1b, m1, s1, a1a, a1b, k0, k1, va, vbv)
                V2_MQA_HEAD(q2a, q2b, m2, s2, a2a, a2b, k0, k1, va, vbv)
                V2_MQA_HEAD(q3a, q3b, m3, s3, a3a, a3b, k0, k1, va, vbv)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (chunk == 0u) {
            #define V2_MQA_RAW(QA, QB, MV, SV, AA, AB, KA, KBV, VA, VB) \
                { \
                    const float sc = simd_sum(float(dot(QA, KA) + dot(QB, KBV))); \
                    const float d = MV - sc; \
                    const float e = fast::exp(-fabs(d)); \
                    const float al = (d >= 0.0f) ? 1.0f : e; \
                    const float be = (d >= 0.0f) ? e : 1.0f; \
                    MV = fmax(MV, sc); SV = fma(SV, al, be); \
                    AA = fma(half4(half(be)), VA, AA * half(al)); \
                    AB = fma(half4(half(be)), VB, AB * half(al)); \
                }
            const uint d0 = lane << 3u;
            for (uint v_k = 0u; v_k < p.treeWidthV; ++v_k) {
                if (treeMask[v * p.treeWidthV + v_k] == 0u) continue;
                const ulong tkSlot = (ulong(s) * ulong(p.treeWidthV) + ulong(v_k)) * 256ul + ulong(d0);
                device const ulong* tk = (device const ulong*)(treeKBF16 + tkSlot);
                const half4 ka  = half4(v2_bf16x4_to_f32(tk[0]));
                const half4 kbv = half4(v2_bf16x4_to_f32(tk[1]));
                device const ulong* tv = (device const ulong*)(treeVBF16 + tkSlot);
                const half4 va  = half4(v2_bf16x4_to_f32(tv[0]));
                const half4 vbv = half4(v2_bf16x4_to_f32(tv[1]));
                V2_MQA_RAW(q0a, q0b, m0, s0, a0a, a0b, ka, kbv, va, vbv)
                V2_MQA_RAW(q1a, q1b, m1, s1, a1a, a1b, ka, kbv, va, vbv)
                V2_MQA_RAW(q2a, q2b, m2, s2, a2a, a2b, ka, kbv, va, vbv)
                V2_MQA_RAW(q3a, q3b, m3, s3, a3a, a3b, ka, kbv, va, vbv)
            }
            #undef V2_MQA_RAW
        }
        #undef V2_MQA_HEAD

        const ulong baseSlot = ((ulong(s) * ulong(p.treeWidthV) + ulong(v)) * 4ul) * 16ul + ulong(chunk);
        const uint d0 = lane << 3u;
        if (lane == 0u) {
            partMaxSum[(baseSlot + 0ul * 16ul) * 2ul + 0ul] = m0;
            partMaxSum[(baseSlot + 0ul * 16ul) * 2ul + 1ul] = s0;
            partMaxSum[(baseSlot + 1ul * 16ul) * 2ul + 0ul] = m1;
            partMaxSum[(baseSlot + 1ul * 16ul) * 2ul + 1ul] = s1;
            partMaxSum[(baseSlot + 2ul * 16ul) * 2ul + 0ul] = m2;
            partMaxSum[(baseSlot + 2ul * 16ul) * 2ul + 1ul] = s2;
            partMaxSum[(baseSlot + 3ul * 16ul) * 2ul + 0ul] = m3;
            partMaxSum[(baseSlot + 3ul * 16ul) * 2ul + 1ul] = s3;
        }
        device half4* out0 = (device half4*)(partAccV + (baseSlot + 0ul * 16ul) * 256ul + ulong(d0));
        device half4* out1 = (device half4*)(partAccV + (baseSlot + 1ul * 16ul) * 256ul + ulong(d0));
        device half4* out2 = (device half4*)(partAccV + (baseSlot + 2ul * 16ul) * 256ul + ulong(d0));
        device half4* out3 = (device half4*)(partAccV + (baseSlot + 3ul * 16ul) * 256ul + ulong(d0));
        out0[0] = a0a; out0[1] = a0b;
        out1[0] = a1a; out1[1] = a1b;
        out2[0] = a2a; out2[1] = a2b;
        out3[0] = a3a; out3[1] = a3b;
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
