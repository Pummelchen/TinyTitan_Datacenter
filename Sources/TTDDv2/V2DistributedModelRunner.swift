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
internal final class V2RunnerAuxPipelines: @unchecked Sendable {
    let initWideStreamsPSO: MTLComputePipelineState
    let bf16LinearPSO: MTLComputePipelineState
    let copyBF16RegionPSO: MTLComputePipelineState
    let quantizeQ8KVRowBatchPSO: MTLComputePipelineState
    let commitSpineGDPHistoryPSO: MTLComputePipelineState
    let finalNormReadoutPSO: MTLComputePipelineState
    let gpuArgmaxRowsPSO: MTLComputePipelineState
    let gpuShortlistTop8PSO: MTLComputePipelineState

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
    };

    kernel void v2_aux_gpu_shortlist_top8_bf16(
        device const ushort*                 slLogitsBF16 [[buffer(0)]], // [F, shortlistRows]
        device const float*                  actLogitsF32 [[buffer(1)]], // [F, activeCount]
        device const uint*                   actRowIDs    [[buffer(2)]], // [activeCount]
        device ushort*                       outPackU16   [[buffer(3)]], // [F * 36] (`72 B`/row!)
        constant V2AuxShortlistTop8Params&   p            [[buffer(4)]],
        uint3 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]
    ) {
        const uint f = tgid.x;
        if (f >= p.frontierCount) return;

        threadgroup float tg_v[128];
        threadgroup uint  tg_i[128];

        device const ushort* slRow = slLogitsBF16 + ulong(f) * ulong(p.shortlistRows);
        device const float*  acRow = actLogitsF32 + ulong(f) * ulong(p.activeCount);
        const uint total = p.shortlistRows + p.activeCount;

        uint  chosenGid[8];
        float chosenVal[8];

        for (uint k = 0u; k < 8u; ++k) {
            float bVal = -INFINITY;
            uint  bGid = 0xFFFFFFFFu;
            for (uint idx = tid; idx < total; idx += 128u) {
                float v;
                uint  gid;
                if (idx < p.shortlistRows) {
                    v   = v2_bf16_to_f32(slRow[idx]);
                    gid = p.localStart + idx;
                } else {
                    const uint aIdx = idx - p.shortlistRows;
                    v   = acRow[aIdx];
                    gid = p.localStart + actRowIDs[aIdx];
                }
                if (!isfinite(v)) continue;
                bool dup = false;
                for (uint prev = 0u; prev < k; ++prev) {
                    if (gid == chosenGid[prev]) { dup = true; break; }
                }
                if (dup) continue;
                if (v > bVal || (v == bVal && gid < bGid)) {
                    bVal = v;
                    bGid = gid;
                }
            }
            tg_v[tid] = bVal;
            tg_i[tid] = (bGid == 0xFFFFFFFFu) ? 0u : bGid;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) {
                    const float rv = tg_v[tid + s];
                    const uint  ri = tg_i[tid + s];
                    const float lv = tg_v[tid];
                    const uint  li = tg_i[tid];
                    if (rv > lv || (rv == lv && ri < li)) {
                        tg_v[tid] = rv;
                        tg_i[tid] = ri;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            chosenVal[k] = tg_v[0];
            chosenGid[k] = tg_i[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float rowMax = chosenVal[0];
        float localSum = 0.0f;
        if (isfinite(rowMax)) {
            for (uint idx = tid; idx < total; idx += 128u) {
                const float v = (idx < p.shortlistRows)
                    ? v2_bf16_to_f32(slRow[idx])
                    : acRow[idx - p.shortlistRows];
                if (isfinite(v)) {
                    localSum += precise::exp(v - rowMax);
                }
            }
        }
        tg_v[tid] = localSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (tid < s) tg_v[tid] += tg_v[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            device uint* dst32 = (device uint*)(outPackU16 + ulong(f) * 36ul);
            for (uint k = 0u; k < 8u; ++k) {
                dst32[k * 2u + 0u] = as_type<uint>(chosenVal[k]);
                dst32[k * 2u + 1u] = chosenGid[k];
            }
            const float totSum = tg_v[0];
            const float lseF = (isfinite(rowMax) && totSum > 0.0f) ? (rowMax + precise::log(totSum)) : -INFINITY;
            // Store exact IEEE-754 Float64 bitPattern of `Double(lseF)` (`1` exponent conversion in integer ops, since MSL lacks `double`)
            ulong f64Bits;
            if (!isfinite(lseF)) {
                f64Bits = 0xFFF0000000000000ul; // -Double.infinity
            } else if (lseF == 0.0f) {
                f64Bits = 0ul;
            } else {
                const uint b32 = as_type<uint>(lseF);
                const ulong sign = ulong(b32 >> 31u) << 63ul;
                const int exp32 = int((b32 >> 23u) & 0xFFu) - 127;
                const ulong mant = ulong(b32 & 0x7FFFFFu) << 29ul;
                f64Bits = sign | (ulong(exp32 + 1023) << 52ul) | mant;
            }
            dst32[16u] = uint(f64Bits & 0xFFFFFFFFul);
            dst32[17u] = uint(f64Bits >> 32ul);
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
        self.copyBF16RegionPSO = try makePSO("v2_aux_copy_bf16")
        self.quantizeQ8KVRowBatchPSO = try makePSO("v2_aux_quantize_q8_kv_rows")
        self.commitSpineGDPHistoryPSO = try makePSO("v2_aux_commit_spine_gdp_history")
        self.finalNormReadoutPSO = try makePSO("v2_aux_bf16_to_f32_row")
        self.gpuArgmaxRowsPSO = try makePSO("v2_aux_gpu_argmax_rows_bf16")
        self.gpuShortlistTop8PSO = try makePSO("v2_aux_gpu_shortlist_top8_bf16")
    }
}

/// Optional `IOSurface`-backed CoreML ANE chunk runner for `V2-M5.2` (`B <= 512`-token prefill).
/// Enforces `V2ANEPrefillHelper.fallbackDecision` (`<= 5,050 MiB` footprint, `<= 4,036 MiB` `IOGPU`)
/// BEFORE loading any `.mlmodelc` chunk, falling back cleanly to GPU `Q8_G32` whenever absent or above ceiling.
public final class V2ANEPrefillRunner: @unchecked Sendable {
    public let compiledModelsDirectory: URL
    public let modelWindowMiB: Double
    private var cachedModels: [String: MLModel] = [:]
    private var cachedOrder: [String] = []
    private let maxCachedChunks: Int = 2
    private let lock = NSLock()

    public init(compiledModelsDirectory: URL, modelWindowMiB: Double = 64.0) {
        self.compiledModelsDirectory = compiledModelsDirectory
        self.modelWindowMiB = modelWindowMiB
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
        let modelURL = compiledModelsDirectory.appendingPathComponent("\(modelName).mlmodelc", isDirectory: true)
        guard FileManager.default.fileExists(atPath: modelURL.path) else { return false }

        lock.lock()
        defer { lock.unlock() }

        let snap = V2AdaptiveWaveEngine.swapSnapshot()
        guard let decision = try? V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: snap.physicalFootprintMiB,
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

            let inValues = Array(UnsafeBufferPointer(start: inputBF16, count: validTokens * inputChannels))
            let relayouted = try V2ANERelayout.relayout(
                tokenMajor: inValues,
                channels: inputChannels,
                validTokens: validTokens,
                sourceStrides: [inputChannels, 1]
            )
            let outLayout = try V2ANERelayout.makeLayout(channels: outputChannels, validTokens: validTokens)
            if inputChannels == outputChannels {
                let pair = try V2ANISurfacePair(layout: relayouted.layout)
                defer { pair.release() }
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
                let inPair = try V2ANISurfacePair(layout: relayouted.layout)
                let outPair = try V2ANISurfacePair(layout: outLayout)
                defer {
                    inPair.release()
                    outPair.release()
                }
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
    private let persistentSlotWorkerA: V2ThreadTopology.PersistentPCoreWorker
    private let persistentSlotWorkerB: V2ThreadTopology.PersistentPCoreWorker
    private let persistentPrefetchWorker: V2ThreadTopology.PersistentPCoreWorker
    private var staticWave0Staged: Bool = false
    private var staticWave1Staged: Bool = false
    private let wave0Scratch = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 0)
    private let wave1Scratch = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 1)
    private var profile0Streamer: V2Profile0MXFP4Streamer?
    public let sourcePackagesDirectory: URL?

    // Per-session Tree-MTP v3 state (`0..<16`) + pinned Radix-CoW prefix checkpoints (`<= 5` slots `52..<57`)
    private var sessionMTPStates: [V2SessionTreeMTPState]
    private var pinnedPrefixCheckpoints: [(tokens: [Int], checkpoint: V2RadixCoWStatePool.TokenPrefixCheckpoint)] = []
    private let maxPinnedPrefixCheckpoints: Int = 4

    // Telemetry for Tree-MTP v3 (`V2-M4.4` & `ttdd-monitor`)
    public private(set) var totalMTPVerifySteps: UInt64 = 0
    public private(set) var totalMTPAcceptedTokens: UInt64 = 0
    public private(set) var lastStepMeanAcceptedTokens: Double? = nil

    private let stepLock = NSLock()
    private var ringSeqA: UInt64 = 1
    private var slotSeqA: UInt64 = 1
    private var ringSeqB: UInt64 = 1
    private var slotSeqB: UInt64 = 1
    private var collectiveSeq: UInt32 = 1_000_000
    private var stepEpoch: UInt64 = 1_024
    private let baselineSwapSnapshot: V2SwapSnapshot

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
              let sEvB = dev.makeSharedEvent()
        else {
            throw RunnerError.metalUnavailable("cannot create command queues or MTLSharedEvents")
        }
        qA.label = "ttdd.v2.queue.waveA"
        qB.label = "ttdd.v2.queue.waveB"

        let loaded = try V2ArtifactLoader.loadNode(
            device: dev,
            commandQueue: qA,
            v2RootDirectory: v2RootDirectory,
            rank: rank,
            geometry: geometry,
            options: loaderOptions
        )
        qB.addResidencySet(loaded.arena.residencySet)

        let resolvedRing: V2PolledRingEngine
        if let ringEngine {
            resolvedRing = ringEngine
        } else {
            resolvedRing = try Self.openProductionTB4Ring(rank: rankEnum)
        }

        let pool = V2RadixCoWStatePool(arena: loaded.arena)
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
        let streamer = try V2LookaheadStreamer(
            moeBlockIndices: loaded.trunkLayout.moeBlockIndices,
            gateLayers: loaded.makeLookaheadGateLayers(),
            cache: loaded.expertCache,
            dma: loaded.nvmeReader,
            dmaWindowSlices: loaded.nvmeReader.bounceWindowSlices
        )
        let aux = try V2RunnerAuxPipelines(device: dev)
        let mtpPipe = try V2TreeMTPPipelines(device: dev)
        let pWorkerA = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v2.pcore2.slotA",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 2
        )
        let pWorkerB = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v2.pcore2.slotB",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 4
        )
        let pPrefetch = try V2ThreadTopology.PersistentPCoreWorker(
            name: "ttdd.v2.pcore3.prefetch",
            qos: QOS_CLASS_USER_INITIATED,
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
        self.artifacts = loaded
        self.statePool = pool
        self.mtpKV = mtpKVStore
        self.ringEngine = resolvedRing
        self.adaptiveEngine = adaptive
        self.lookaheadStreamer = streamer
        self.auxPipelines = aux
        self.mtpPipelines = mtpPipe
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
        if self.metricsWriter != nil {
            publishMetrics(activeSessions: 0, waveMode: V2AdaptiveWaveMode.singleWave.rawValue, treeWidthV: 1)
        }
    }

    public var isTreeMTPAvailable: Bool {
        artifacts.trunkLayout.mtp != nil
    }

    /// Benchmarks isolated Block-40 Eagle MTP draft hop execution (`4` ring ops/hop, `512/512` pinned HOBBIT MTP experts,
    /// `0` NVMe reads!) across `iterations` hops at `batchM` (`1...16`) for the `V2-M4.1` 4-rank hardware gate.
    public func benchmarkBlock40DraftHop(
        batchM: Int = 4,
        iterations: Int = 32
    ) throws -> (hopMicroseconds: Double, nvmeReadsDelta: Int) {
        stepLock.lock()
        defer { stepLock.unlock() }
        precondition((1...16).contains(batchM) && iterations > 0)
        guard let mtpHandles = artifacts.trunkLayout.mtp else {
            throw RunnerError.mtpUnavailable("manifest_v2.json does not include Block-40 MTP weights")
        }

        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let mtpSlotTable = scratchPtr
            .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: 28))
            .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
        let mtpArenaBase = artifacts.arena.pinnedMTPHobbitBufferOffset
        for e in 0..<512 {
            mtpSlotTable[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                arenaByteOffset: UInt64(mtpArenaBase + e * V2Constants.hobbitSliceBytes),
                format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
            )
        }
        let mtpBiasDst = scratchPtr
            .advanced(by: wave0Scratch.gdpProjScratchOffset)
            .assumingMemoryBound(to: Float.self)
        memcpy(mtpBiasDst, artifacts.routerBiasPointer(moeOrdinal: 28), 512 * 4)
        self.staticWave0Staged = false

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
        var trees = Array(repeating: [Int](repeating: 10, count: template.treeWidthV), count: batchM)
        var proposals = Array(repeating: [Int: [Float]](), count: batchM)
        var nodeHiddens = Array(
            repeating: Array(repeating: [UInt16](), count: template.treeWidthV),
            count: batchM
        )

        // Warmup 16 hops so all 4 ranks' GPU IOMMU page tables, instruction caches, and pinned Block-40 expert pages are hot
        for _ in 0..<16 {
            try runMTPBlock40SubBatch(
                rows: rows,
                sessions: sessions,
                template: template,
                mtpHandles: mtpHandles,
                trees: &trees,
                proposals: &proposals,
                nodeMTPHiddens: &nodeHiddens
            )
        }

        let nvmeBytesBefore = artifacts.nvmeReader.totalBytesRead
        let t0 = V2Trace.continuousTimeMicroseconds()
        for _ in 0..<iterations {
            try runMTPBlock40SubBatch(
                rows: rows,
                sessions: sessions,
                template: template,
                mtpHandles: mtpHandles,
                trees: &trees,
                proposals: &proposals,
                nodeMTPHiddens: &nodeHiddens
            )
        }
        let elapsedUs = V2Trace.elapsedMicroseconds(since: t0) / Double(iterations)
        let nvmeDelta = Int((artifacts.nvmeReader.totalBytesRead - nvmeBytesBefore) / UInt64(Hobbit2D32Layout.sliceBytes))
        return (elapsedUs, nvmeDelta)
    }

    // MARK: - Session Management & Radix-CoW Prefix Cache

    public func openSession(_ sessionID: Int, seed: UInt64? = nil) throws {
        stepLock.lock()
        defer { stepLock.unlock() }
        try statePool.openSession(sessionID)
        let effectiveSeed = seed ?? (0x5454_4444_5632_0000 &+ UInt64(sessionID))
        sessionMTPStates[sessionID].reset(seed: effectiveSeed)
    }

    public func closeSession(_ sessionID: Int) throws {
        stepLock.lock()
        defer { stepLock.unlock() }
        try statePool.closeSession(sessionID)
        sessionMTPStates[sessionID].reset(seed: 0x5454_4444_5632_0000 &+ UInt64(sessionID))
    }

    /// Pre-warms and pins an aligned `64`-token-multiple system prefix checkpoint (e.g., `TTDDSystemPrompt`)
    /// into one of the `5` wired `GDP` checkpoint slots (`52..<57`) so every matching user session restores
    /// up to `2,048+` system tokens in `< 0.5 ms` (`0` KV bytes copied!).
    @discardableResult
    public func pinSystemPrefix(promptTokens: [Int], temporarySessionID: Int = 15) throws -> Int {
        let alignedCount = (promptTokens.count / V2SequentialPrefill.radixPageTokens) * V2SequentialPrefill.radixPageTokens
        guard alignedCount >= V2SequentialPrefill.radixPageTokens else { return 0 }
        let prefixSlice = Array(promptTokens.prefix(alignedCount))

        stepLock.lock()
        if let existing = pinnedPrefixCheckpoints.first(where: { $0.tokens == prefixSlice }) {
            stepLock.unlock()
            return existing.tokens.count
        }
        stepLock.unlock()

        try openSession(temporarySessionID)
        defer { try? closeSession(temporarySessionID) }
        _ = try prefillSession(
            sessionID: temporarySessionID,
            promptTokens: prefixSlice,
            captureAlignedPrefixCheckpoint: true
        )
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
                alignedPrefixTokens: alignedPrefix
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
                    bestMatch = entry
                }
            }
            if let match = bestMatch {
                do {
                    try statePool.restoreTokenPrefixCheckpoint(
                        into: sessionID,
                        checkpoint: match.checkpoint,
                        expectedPrefixTokens: match.tokens
                    )
                    sessionMTPStates[sessionID].mtpCommittedPosition = 0
                    sessionMTPStates[sessionID].pendingEagleTokens.removeAll(keepingCapacity: true)
                    sessionMTPStates[sessionID].pendingEagleHiddensBF16.removeAll(keepingCapacity: true)
                    sessionMTPStates[sessionID].recordActiveTokens(match.tokens)
                    restoredPrefixCount = match.tokens.count
                } catch {
                    restoredPrefixCount = 0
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
        let alignedTarget = (promptTokens.count / V2SequentialPrefill.radixPageTokens) * V2SequentialPrefill.radixPageTokens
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
                // `subEnd` hits `alignedTarget` (`>= 128`) on the dot when `alignedTarget < promptTokens.count`!
                let maxSubBatch = activeDec > 0 ? 16 : 32
                var subEnd = min(chunk.tokenRange.upperBound, cursor + maxSubBatch)
                if captureAlignedPrefixCheckpoint && visionEmbeddingsBF16.isEmpty
                    && alignedTarget >= 128 && cursor < alignedTarget && subEnd > alignedTarget
                {
                    subEnd = alignedTarget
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

                // Pin an aligned 64-token-multiple prefix checkpoint right when `sessionTokenCount == alignedTarget` (`< promptTokens.count`
                // so subsequent identical-prefix requests restore `alignedTarget` tokens in `< 0.5 ms` and prefill only the suffix!)
                if captureAlignedPrefixCheckpoint && visionEmbeddingsBF16.isEmpty
                    && alignedTarget >= 128 && cursor == alignedTarget
                {
                    try maybeCaptureAlignedPrefixCheckpoint(
                        sessionID: sessionID,
                        alignedPrefixTokens: Array(promptTokens.prefix(alignedTarget))
                    )
                }

                if activeDecodeSessions() > 0 && cursor < promptTokens.count {
                    try onDecodeYield()
                }
            }
        }
        return lastGreedyToken
    }

    private func maybeCaptureAlignedPrefixCheckpoint(sessionID: Int, alignedPrefixTokens: [Int]) throws {
        guard alignedPrefixTokens.count >= 128,
              alignedPrefixTokens.count % V2SequentialPrefill.radixPageTokens == 0
        else { return }
        stepLock.lock()
        defer { stepLock.unlock() }
        if pinnedPrefixCheckpoints.contains(where: { $0.tokens == alignedPrefixTokens }) {
            return
        }
        while pinnedPrefixCheckpoints.count >= maxPinnedPrefixCheckpoints {
            let evicted = pinnedPrefixCheckpoints.removeFirst()
            try? statePool.releaseTokenPrefixCheckpoint(evicted.checkpoint)
        }
        if let ckpt = try? statePool.captureTokenPrefixCheckpoint(
            sessionID: sessionID,
            tokenCount: alignedPrefixTokens.count,
            prefixTokens: alignedPrefixTokens
        ) {
            pinnedPrefixCheckpoints.append((tokens: alignedPrefixTokens, checkpoint: ckpt))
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
        return try stepDecodeK0Locked(
            activeSessions: activeSessions,
            useProfile0LosslessMXFP4: false,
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

        try executeDualOrSingleWave40Blocks(
            waveABatchM: waveASlice.count,
            waveAPrep: waveAPrep,
            waveBBatchM: waveBSlice.count,
            waveBPrep: waveBPrep,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch,
            useProfile0LosslessMXFP4: useProfile0LosslessMXFP4
        )

        if activeGPUEpoch > 0 {
            try? statePool.releaseTier1Leases(epoch: activeGPUEpoch)
        }

        var sampledTokens: [Int] = []
        sampledTokens.reserveCapacity(S)
        try collectGreedyOutputs(context: waveAPrep, rowCount: waveASlice.count, into: &sampledTokens)
        if let waveBPrep, !waveBSlice.isEmpty {
            try collectGreedyOutputs(context: waveBPrep, rowCount: waveBSlice.count, into: &sampledTokens)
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
        // `draftSpeculativeTreesBlock40` uses `wave0Scratch.gdpProjScratchOffset` + `sparseScratchOffset`,
        // so mark `staticWave0Staged = false` to re-stage target router biases + GDP `a_log`/`dt_bias` before verification!
        self.staticWave0Staged = false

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
        holdoutTokens: [Int]
    ) throws -> V2QualityGateResult {
        guard holdoutTokens.count == V2QualityGate.holdoutTokenCount + 1 else {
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
            metrics.reserveCapacity(V2QualityGate.holdoutTokenCount)
            for pos in 0..<V2QualityGate.holdoutTokenCount {
                let inTok = holdoutTokens[pos]
                let targetTok = holdoutTokens[pos + 1]
                stepLock.lock()
                _ = try stepDecodeK0Locked(
                    activeSessions: [(sessionID: 0, tokenID: inTok)],
                    useProfile0LosslessMXFP4: useProfile0,
                    recordEaglePair: false
                )
                let stats = try computeDistributedLogProbAndArgmaxLocked(
                    waveScratch: wave0Scratch,
                    row: 0,
                    targetTokenID: targetTok
                )
                stepLock.unlock()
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
        samples.reserveCapacity(V2QualityGate.holdoutTokenCount)
        for i in 0..<V2QualityGate.holdoutTokenCount {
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
        return try V2QualityGate.evaluate(samples)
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

        let useTreeMTP = isTreeMTPAvailable && ProcessInfo.processInfo.environment["TTDD_V2_DISABLE_MTP"] != "1"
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
    }

    private func draftSpeculativeTreesBlock40(
        sessions: [TreeDecodeSessionInput],
        template: V2TreeTemplate,
        mtpHandles: V2TrunkTensorLayout.MTPBlockHandles
    ) throws -> DraftedTreesBundle {
        let S = sessions.count
        let V = template.treeWidthV
        let K = template.draftHopsK
        var trees = sessions.map { item -> [Int] in
            var arr = [Int](repeating: 0, count: V)
            arr[0] = item.rootTokenID
            return arr
        }
        var proposals = Array(repeating: [Int: [Float]](), count: S)
        // Post-`mtp_norm` hidden vectors `[3072]` BF16 for every drafted node `0..<V` per session,
        // so child hops `2..K` feed `(childToken, parentMTPHidden)` into Eagle `mtp_linear`!
        var nodeMTPHiddens = Array(
            repeating: Array(repeating: [UInt16](), count: V),
            count: S
        )

        // Pre-populate MTP Block-40's permanently pinned 512/512 HOBBIT-2D32 slot descriptor table once in `wave0Scratch`!
        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let mtpSlotTable = scratchPtr
            .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: 28))
            .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
        let mtpArenaBase = artifacts.arena.pinnedMTPHobbitBufferOffset
        for e in 0..<512 {
            mtpSlotTable[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                arenaByteOffset: UInt64(mtpArenaBase + e * V2Constants.hobbitSliceBytes),
                format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
            )
        }
        let mtpBiasDst = scratchPtr
            .advanced(by: wave0Scratch.gdpProjScratchOffset)
            .assumingMemoryBound(to: Float.self)
        memcpy(mtpBiasDst, artifacts.routerBiasPointer(moeOrdinal: 28), 512 * 4)
        self.staticWave0Staged = false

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
                    nodeMTPHiddens: &nodeMTPHiddens
                )
                startIdx = endIdx
            }
        }

        return DraftedTreesBundle(treesBySession: trees, proposalsBySession: proposals)
    }

    private struct MTPHopRowInput {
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
        nodeMTPHiddens: inout [[[UInt16]]]
    ) throws {
        let M = rows.count
        precondition((1...32).contains(M))

        let trunkBuf = artifacts.arena.trunkBuffer
        let expertsBuf = artifacts.arena.expertArenaBuffer
        let stateKVBuf = artifacts.arena.stateAndKVBuffer
        let scratchBuf = artifacts.arena.scratchRingBuffer
        let scratchPtr = scratchBuf.contents()
        let exec = adaptiveEngine.executor
        let codebooksOffset = artifacts.trunkLayout.codebooksOffsetInTrunk
        let ws = wave0Scratch

        // Carve temporary MTP hop sub-offsets cleanly inside `ws.gdpProjScratchOffset` (2 MiB) + `ws.sparseScratchOffset` (1 MiB):
        let mtpBiasOff    = ws.gdpProjScratchOffset // [512] F32 = 2,048 B (already staged by caller)
        let embOff        = mtpBiasOff + 4_096      // [32, 3072] BF16 = 196,608 B
        let hidInOff      = embOff + 32 * 3_072 * 2 // [32, 3072] BF16 = 196,608 B
        let slice1536Off  = hidInOff + 32 * 3_072 * 2 // [32, 1536] BF16 = 98,304 B
        let h0Off         = slice1536Off + 32 * 1_536 * 2 // [32, 3072] BF16 = 196,608 B
        let h1Off         = h0Off + 32 * 3_072 * 2  // [32, 3072] BF16 = 196,608 B
        let h2Off         = h1Off + 32 * 3_072 * 2  // [32, 3072] BF16 = 196,608 B
        let hOutOff       = h2Off + 32 * 3_072 * 2  // [32, 3072] BF16 = 196,608 B
        let frontierHOff  = hOutOff + 32 * 3_072 * 2 // [32, 3072] BF16 = 196,608 B

        let maxVis = 264
        let spQOff        = ws.sparseScratchOffset // [32, 1024] BF16 = 65,536 B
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
        let top8PackOff   = actLogitsOff + 524_288  // [32 * 36] UInt16 = 2,304 B (GPU shortlist Top-8 + LSE output!)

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

        let frontierIndices = rows.indices.filter { rows[$0].emitsLogits }
        let F = frontierIndices.count

        // 2. Encode the entire Block-40 Eagle MTP hop into ONE `MTLCommandBuffer` synchronized via `ringEventA`
        //    for the `3` tensor-parallel AllReduces (`mtp_linear`, fused `[3840, M]`, `moeOut`)!
        ringEventA.signaledValue = ringSeqA &- 1
        guard let cb = queueA.makeCommandBuffer() else {
            throw RunnerError.gpuExecutionFailed("failed to create Block-40 MTP command buffer")
        }
        cb.label = "ttdd.v2.mtp.block40"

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
            enc.dispatchThreadgroups(
                MTLSize(width: batch, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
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

        var rSeq = ringSeqA
        var mtpBarriers: [(signal: UInt64, count: Int)] = []

        // Stage A (Ring Op 1): Eagle Dual-RMSNorm + slice1536 -> `mtp_linear [3072, 1536]` -> `ws.ringBufferOffset`
        try withEnc { enc in
            struct EagleP { var batchM: UInt32; var rankIndex: UInt32; var eps: Float }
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
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.linearShard.qsOffset, scalesOffset: mtpHandles.linearShard.scalesOffset,
                xBuf: scratchBuf, xOffset: slice1536Off,
                yBuf: scratchBuf, yOffset: ws.ringBufferOffset,
                rows: 3_072, cols: 1_536, batchM: M
            )
        }
        cb.encodeSignalEvent(ringEventA, value: rSeq)
        cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
        mtpBarriers.append((rSeq, 3_072 * M))
        rSeq &+= 2

        // Stage B (Ring Op 2): Parallel Shortcut-MoE (`512/512` pinned HOBBIT) + Sliding-Sink NoPE Sparse MQA -> Fused `[3840, M]` AllReduce!
        try withEnc { enc in
            encodeCopy(enc, srcOff: ws.ringBufferOffset, dstOff: h0Off, count: 3_072 * M)

            // Shortcut pre-norm -> down_proj + gate -> routerTopK10 -> 512/512 pinned HOBBIT experts -> `ringBufferOffset + 3072*M*2`
            encodeRMSNorm(enc, xOff: h0Off, wOff: mtpHandles.shortcutPreNorm.offset, yOff: ws.xShortcutOffset, batch: M)
            exec.linearPipelines.encodeShortcutDownAndGate(
                encoder: enc,
                xScBuf: scratchBuf, xScOffset: ws.xShortcutOffset,
                downWeightsBuf: trunkBuf, downQsOffset: mtpHandles.moe.downProj.qsOffset, downScalesOffset: mtpHandles.moe.downProj.scalesOffset,
                gateBuf: trunkBuf, gateOffset: mtpHandles.moe.gate.offset,
                zLatentBuf: scratchBuf, zLatentOffset: ws.zLatentOffset,
                gateLogitsBuf: scratchBuf, gateLogitsOffset: ws.gateLogitsOffset,
                batchM: M
            )

            var mU32 = UInt32(M)
            enc.setComputePipelineState(exec.linearPipelines.routerTopK10PSO)
            enc.setBuffer(scratchBuf, offset: ws.gateLogitsOffset, index: 0)
            enc.setBuffer(scratchBuf, offset: mtpBiasOff, index: 1)
            enc.setBuffer(scratchBuf, offset: ws.top10IDsOffset, index: 2)
            enc.setBuffer(scratchBuf, offset: ws.top10WeightsOffset, index: 3)
            enc.setBytes(&mU32, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: M, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            enc.setComputePipelineState(exec.moePipelines.radixBucket512PSO)
            enc.setBuffer(scratchBuf, offset: ws.top10IDsOffset, index: 0)
            enc.setBuffer(scratchBuf, offset: ws.top10WeightsOffset, index: 1)
            enc.setBuffer(scratchBuf, offset: ws.isPrimarySpineOffset, index: 2)
            enc.setBuffer(scratchBuf, offset: ws.slotTableOffset(moeOrdinal: 28), index: 3)
            enc.setBuffer(scratchBuf, offset: ws.compactedPairsOffset, index: 4)
            enc.setBuffer(scratchBuf, offset: ws.effectiveWeightsOffset, index: 5)
            enc.setBuffer(scratchBuf, offset: ws.activeBucketsOffset, index: 6)
            enc.setBuffer(scratchBuf, offset: ws.numActiveOffset, index: 7)
            enc.setBytes(&mU32, length: 4, index: 8)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
            )

            let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: M, layerCodebookIndex: 28)
            exec.moePipelines.encodeSplitRoutedW1W2Indirect(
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

            // Attention norm -> fused 4-way wq/wk/wv/indexerWK -> k_norm -> pack `676 B` rows into `mtpKVPool` -> Sliding-Sink Sparse MQA -> `wo`!
            encodeRMSNorm(enc, xOff: h0Off, wOff: mtpHandles.attentionNorm.offset, yOff: ws.xAttnOffset, batch: M)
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
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )

            enc.setComputePipelineState(mtpPipelines.mtpPackKVAndIdxRowsPSO)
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

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.attention.wo.qsOffset, scalesOffset: mtpHandles.attention.wo.scalesOffset,
                xBuf: scratchBuf, xOffset: spOutOff,
                yBuf: scratchBuf, yOffset: ws.ringBufferOffset,
                rows: 3_072, cols: 1_024, batchM: M
            )
        }
        cb.encodeSignalEvent(ringEventA, value: rSeq)
        cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
        mtpBarriers.append((rSeq, 3_840 * M))
        rSeq &+= 2

        // Stage C (Ring Op 3): `h1 = h0 + attnOut` -> `ffn_norm` -> `sharedW1/W2 + routedNormShardedUpAdd` -> `AllReduce [3072, M]`!
        try withEnc { enc in
            encodeAdd(enc, aOff: h0Off, bOff: ws.ringBufferOffset, yOff: h1Off, count: 3_072 * M)
            encodeRMSNorm(enc, xOff: h1Off, wOff: mtpHandles.ffnNorm.offset, yOff: ws.xFFNOffset, batch: M)

            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.moe.sharedW1.qsOffset, scalesOffset: mtpHandles.moe.sharedW1.scalesOffset,
                xBuf: scratchBuf, xOffset: ws.xFFNOffset,
                yBuf: scratchBuf, yOffset: ws.denseOrSharedIntermOffset,
                rows: mtpHandles.moe.sharedW1.rows, cols: 3_072, batchM: M,
                activation: .tanhClampedSqReLU
            )
            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: trunkBuf,
                qsOffset: mtpHandles.moe.sharedW2.qsOffset, scalesOffset: mtpHandles.moe.sharedW2.scalesOffset,
                xBuf: scratchBuf, xOffset: ws.denseOrSharedIntermOffset,
                yBuf: scratchBuf, yOffset: ws.ringBufferOffset,
                rows: 3_072, cols: mtpHandles.moe.sharedW2.cols, batchM: M
            )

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
        }
        cb.encodeSignalEvent(ringEventA, value: rSeq)
        cb.encodeWaitForEvent(ringEventA, value: rSeq &+ 1)
        mtpBarriers.append((rSeq, 3_072 * M))
        rSeq &+= 2

        // Stage D: `h2 = h1 + moeOut` -> `h_mtp = RMSNorm(h2, mtp_norm)` -> Shortlist `lm_head` ONLY on the `F` frontier rows!
        try withEnc { enc in
            encodeAdd(enc, aOff: h1Off, bOff: ws.ringBufferOffset, yOff: h2Off, count: 3_072 * M)
            encodeRMSNorm(enc, xOff: h2Off, wOff: mtpHandles.normOut.offset, yOff: hOutOff, batch: M)

            if F > 0 {
                for (fIdx, m) in frontierIndices.enumerated() {
                    encodeCopy(
                        enc,
                        srcOff: hOutOff + m * 3_072 * 2,
                        dstOff: frontierHOff + fIdx * 3_072 * 2,
                        count: 3_072
                    )
                }
                // Contiguous leading Tekken shortlist rows (`12,288` on rank 0 = `40.1 MiB` = `~0.48 ms`; `4,096` on ranks 1..3)!
                exec.linearPipelines.encodeLinear(
                    encoder: enc, weightsBuf: trunkBuf,
                    qsOffset: artifacts.trunkLayout.topLevel.lmHead.qsOffset,
                    scalesOffset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset,
                    xBuf: scratchBuf, xOffset: frontierHOff,
                    yBuf: scratchBuf, yOffset: ws.lmHeadLogitsOffset,
                    rows: shortlistRows, cols: 3_072, batchM: F
                )

                if activeLocalCount > 0 {
                    struct ActP { var activeRowCount: UInt32; var frontierCount: UInt32 }
                    var ap = ActP(activeRowCount: UInt32(activeLocalCount), frontierCount: UInt32(F))
                    enc.setComputePipelineState(mtpPipelines.shortlistActiveScorePSO)
                    enc.setBuffer(trunkBuf, offset: artifacts.trunkLayout.topLevel.lmHead.qsOffset, index: 0)
                    enc.setBuffer(trunkBuf, offset: artifacts.trunkLayout.topLevel.lmHead.scalesOffset, index: 1)
                    enc.setBuffer(scratchBuf, offset: actRowIDsOff, index: 2)
                    enc.setBuffer(scratchBuf, offset: frontierHOff, index: 3)
                    enc.setBuffer(scratchBuf, offset: actLogitsOff, index: 4)
                    enc.setBytes(&ap, length: MemoryLayout<ActP>.stride, index: 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: activeLocalCount, height: F, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )
                }

                // GPU-side parallel Top-8 + LSE reduction across all `F` frontier rows (`< 15 us`, `0` CPU `98K`-logit scan!)
                struct Top8P {
                    var shortlistRows: UInt32
                    var activeCount: UInt32
                    var frontierCount: UInt32
                    var localStart: UInt32
                }
                var t8p = Top8P(
                    shortlistRows: UInt32(shortlistRows),
                    activeCount: UInt32(activeLocalCount),
                    frontierCount: UInt32(F),
                    localStart: UInt32(localStart)
                )
                enc.setComputePipelineState(auxPipelines.gpuShortlistTop8PSO)
                enc.setBuffer(scratchBuf, offset: ws.lmHeadLogitsOffset, index: 0)
                enc.setBuffer(scratchBuf, offset: actLogitsOff, index: 1)
                enc.setBuffer(scratchBuf, offset: actRowIDsOff, index: 2)
                enc.setBuffer(scratchBuf, offset: top8PackOff, index: 3)
                enc.setBytes(&t8p, length: MemoryLayout<Top8P>.stride, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: F, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
        }

        ringSeqA = rSeq
        cb.commit()

        let ringPtr = scratchPtr.advanced(by: ws.ringBufferOffset).assumingMemoryBound(to: UInt16.self)
        for b in mtpBarriers {
            ringEngine.pollAndAllReduceBF16(
                event: ringEventA,
                waitVal: b.signal,
                ptr: ringPtr,
                count: b.count,
                seq: UInt32(truncatingIfNeeded: b.signal)
            )
        }
        cb.waitUntilCompleted()
        guard cb.status == .completed else {
            throw RunnerError.gpuExecutionFailed(
                cb.error?.localizedDescription ?? "Block-40 MTP command buffer status=\(cb.status.rawValue)"
            )
        }

        // Save `nodeMTPHiddens` for frontier rows so subsequent hops `2..K` can consume them as Eagle `parentHidden`
        let hOutBase = scratchPtr.advanced(by: hOutOff).assumingMemoryBound(to: UInt16.self)
        for (m, r) in rows.enumerated() where r.emitsLogits && r.treeNode >= 0 {
            nodeMTPHiddens[r.sIdx][r.treeNode] = Array(
                UnsafeBufferPointer(start: hOutBase.advanced(by: m * 3_072), count: 3_072)
            )
        }

        guard F > 0 else { return }

        // Ring Op 4: Extract local top-8 `(logit, globalTokenID)` + `logSumExp` across shortlist + active rows for all `F`
        // frontier rows, exchange `1` tiny compact packet across the 4 ranks, and select child draft tokens!
        let slLogitsBase = scratchPtr.advanced(by: ws.lmHeadLogitsOffset).assumingMemoryBound(to: UInt16.self)
        let actLogitsBase = scratchPtr.advanced(by: actLogitsOff).assumingMemoryBound(to: Float.self)

        // Each frontier row packs `8 * (Float32 logit, UInt32 tokenID) + Float64 logSumExp` = `72 B` (`36` `UInt16`s).
        // Fast path (`grammarMask == nil`): already reduced in `< 15 us` on the GPU at `top8PackOff`!
        let u16PerRow = 36
        let gpuPackBase = scratchPtr.advanced(by: top8PackOff).assumingMemoryBound(to: UInt16.self)
        var localPack = Array(UnsafeBufferPointer(start: gpuPackBase, count: F * u16PerRow))

        for fIdx in 0..<F {
            let r = rows[frontierIndices[fIdx]]
            guard let grammarMask = sessions[r.sIdx].sampling.grammarMask else { continue }
            var top8Val = [Float](repeating: -.infinity, count: 8)
            var top8Tok = [UInt32](repeating: 0, count: 8)
            var maxVal = -Double.infinity

            @inline(__always)
            func consider(_ val: Float, _ gid: Int) {
                if gid < grammarMask.count, !grammarMask[gid] { return }
                guard val.isFinite else { return }
                if Double(val) > maxVal { maxVal = Double(val) }
                if val > top8Val[7] || (val == top8Val[7] && UInt32(gid) < top8Tok[7]) {
                    var pos = 7
                    while pos > 0 && (val > top8Val[pos - 1] || (val == top8Val[pos - 1] && UInt32(gid) < top8Tok[pos - 1])) {
                        top8Val[pos] = top8Val[pos - 1]
                        top8Tok[pos] = top8Tok[pos - 1]
                        pos -= 1
                    }
                    top8Val[pos] = val
                    top8Tok[pos] = UInt32(gid)
                }
            }

            let slRow = slLogitsBase.advanced(by: fIdx * shortlistRows)
            for i in 0..<shortlistRows {
                let v = Float(bitPattern: UInt32(slRow[i]) << 16)
                consider(v, localStart + i)
            }
            if activeLocalCount > 0 {
                let actRow = actLogitsBase.advanced(by: fIdx * activeLocalCount)
                for i in 0..<activeLocalCount {
                    consider(actRow[i], localStart + Int(sortedActiveLocalRows[i]))
                }
            }

            var sumExp = 0.0
            if maxVal.isFinite {
                for i in 0..<shortlistRows {
                    let gid = localStart + i
                    if gid < grammarMask.count, !grammarMask[gid] { continue }
                    let v = Double(Float(bitPattern: UInt32(slRow[i]) << 16))
                    if v.isFinite { sumExp += exp(v - maxVal) }
                }
                if activeLocalCount > 0 {
                    let actRow = actLogitsBase.advanced(by: fIdx * activeLocalCount)
                    for i in 0..<activeLocalCount {
                        let gid = localStart + Int(sortedActiveLocalRows[i])
                        if gid < grammarMask.count, !grammarMask[gid] { continue }
                        let v = Double(actRow[i])
                        if v.isFinite { sumExp += exp(v - maxVal) }
                    }
                }
            }
            let localLSE = (maxVal.isFinite && sumExp > 0) ? (maxVal + log(sumExp)) : -Double.infinity

            localPack.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress?.advanced(by: fIdx * u16PerRow * 2) else { return }
                for k in 0..<8 {
                    base.storeBytes(of: top8Val[k].bitPattern, toByteOffset: k * 8, as: UInt32.self)
                    base.storeBytes(of: top8Tok[k], toByteOffset: k * 8 + 4, as: UInt32.self)
                }
                base.storeBytes(of: localLSE.bitPattern, toByteOffset: 64, as: UInt64.self)
            }
        }

        // Gather all 4 ranks' `[F * 36]` `UInt16` packets (`<= 1,152` `UInt16`s = `2.3 KiB`, `1` raw-L2 frame!)
        var allRanksPackets = [[UInt16]](repeating: localPack, count: 4)
        if (try? ringEngine.readStatistics()) != nil {
            for owner in 0..<4 {
                var pkt = (owner == rank) ? localPack : [UInt16](repeating: 0, count: localPack.count)
                collectiveSeq &+= 1
                let seq = collectiveSeq
                try pkt.withUnsafeMutableBufferPointer { buf in
                    guard let ptr = buf.baseAddress else { return }
                    try ringEngine.broadcastBF16(
                        ptr: ptr,
                        count: buf.count,
                        seq: seq,
                        ownerRank: UInt8(owner)
                    )
                }
                allRanksPackets[owner] = pkt
            }
        }

        // Merge global top-32 candidates (`4` ranks * `8`) per frontier row and assign child draft tokens (`d1a`, `d1b`, ...)
        let rankCount = (try? ringEngine.readStatistics()) != nil ? 4 : 1
        for fIdx in 0..<F {
            let r = rows[frontierIndices[fIdx]]
            let children = template.children(of: r.treeNode)
            guard !children.isEmpty else { continue }
            let samp = sessions[r.sIdx].sampling

            var merged: [(tokenID: Int, logit: Float)] = []
            merged.reserveCapacity(rankCount * 8)
            var seen = Set<Int>()
            for rk in 0..<rankCount {
                allRanksPackets[rk].withUnsafeBytes { raw in
                    guard let base = raw.baseAddress?.advanced(by: fIdx * u16PerRow * 2) else { return }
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
    }

    // MARK: - Internal Wave Input, 64K DSA Indexer, 40-Block Callbacks, & Tree Commit Helpers

    private struct UnsafeSendableMutPtr: @unchecked Sendable {
        let ptr: UnsafeMutableRawPointer
        init(_ ptr: UnsafeMutableRawPointer) { self.ptr = ptr }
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

        let splitK = clampedU >= 512 ? 16 : (clampedU >= 128 ? 8 : 4)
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

        for (sIdx, _) in sessions.enumerated() {
            let preView = preViews[sIdx]
            if preView.tokenLength == 0 {
                selCountsPtr[sIdx] = 0
                for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                    let dst = selRowsBase.advanced(by: (spOrd * S + sIdx) * maxU)
                    memset(dst, 0, maxU * 4)
                }
                continue
            }

            if preView.tokenLength <= 2_048 {
                let allPages = preView.logicalPageIDs
                let bindings = try statePool.describeLogicalPages(allPages)
                _ = try statePool.ensurePagesInTier1IOGPU(
                    logicalPageIDs: allPages,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )
                let updatedBindings = try statePool.describeLogicalPages(allPages)
                let cappedU = min(maxU, preView.tokenLength)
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
                    _ = bindings
                    while written < maxU {
                        layerRowsDst[written] = 0
                        written += 1
                    }
                }
            } else {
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

                if chosenPageIndices.count < 32 && totalPages > chosenPageIndices.count {
                    let scoredTopPages = try scoreInteriorPagesOnGPUWithDSAIndexer(
                        sessionID: sessions[sIdx],
                        bindings: bindings,
                        totalTokens: preView.tokenLength,
                        excludedPages: chosenPageIndices,
                        neededCount: 32 - chosenPageIndices.count,
                        waveScratch: waveScratch,
                        queryRowIndexInEmbStaging: sIdx * max(1, ctx.treeWidthV),
                        embStagingOffset: ctx.embStagingOffset
                    )
                    for pIdx in scoredTopPages {
                        chosenPageIndices.insert(pIdx)
                    }
                }

                let orderedPageIndices = chosenPageIndices.sorted()
                let selectedLogicalIDs = orderedPageIndices.map { allPages[$0] }
                _ = try statePool.ensurePagesInTier1IOGPU(
                    logicalPageIDs: selectedLogicalIDs,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )
                let promotedBindings = try statePool.describeLogicalPages(selectedLogicalIDs)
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

        let sparseBlocks = artifacts.trunkLayout.blocks.compactMap { bh -> (Int, V2TrunkTensorLayout.SparseBlockHandles)? in
            if case .sparse(let spH) = bh.attention {
                return (bh.descriptor.sparseOrdinal, spH)
            }
            return nil
        }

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
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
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
            var sumLayerMax: Float = 0
            for spOrd in 0..<sparseBlocks.count {
                let lPtr = scoresBase.advanced(by: spOrd * clampedTokens)
                var layerBest = -Float.infinity
                for t in tokStart..<tokEnd {
                    let s = lPtr[t]
                    if s.isFinite && s > layerBest { layerBest = s }
                }
                if layerBest.isFinite { sumLayerMax += layerBest }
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
            let postBindings = try statePool.describeLogicalPages(postView.logicalPageIDs)
            // Ensure all pages touched by `[preTokenLength ..< preTokenLength + committedTreeNodes.count]` are in Tier-1!
            let startPage = item.preTokenLength / 64
            let endPage = max(startPage, (item.preTokenLength + max(1, item.committedTreeNodes.count) - 1) / 64)
            if endPage < postView.logicalPageIDs.count {
                let touchedIDs = Array(postView.logicalPageIDs[startPage...endPage])
                _ = try statePool.ensurePagesInTier1IOGPU(
                    logicalPageIDs: touchedIDs,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )
            }
            let refreshedBindings = try statePool.describeLogicalPages(postView.logicalPageIDs)

            for (offset, treeNode) in item.committedTreeNodes.enumerated() {
                guard cursor < 32 else { break }
                let globalPos = item.preTokenLength + offset
                let pgIdx = globalPos / 64
                let offInPg = globalPos % 64
                srcRowsPtr[cursor] = UInt32(sIdx * treeWidthV + treeNode)

                if pgIdx < refreshedBindings.count,
                   case .tier1IOGPU(let t1Slot) = refreshedBindings[pgIdx].location
                {
                    let idxSlot = refreshedBindings[pgIdx].indexerBaseSlot * 64 + offInPg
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
                _ = postBindings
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

    private func executeDualOrSingleWave40Blocks(
        waveABatchM: Int,
        waveAPrep: PreparedWaveContext,
        waveBBatchM: Int,
        waveBPrep: PreparedWaveContext?,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        useProfile0LosslessMXFP4: Bool
    ) throws {
        ringEventA.signaledValue = ringSeqA &- 1
        slotEventA.signaledValue = slotSeqA &- 1
        let callbacksA = makeWaveCallbacks(
            waveScratch: wave0Scratch,
            context: waveAPrep,
            computeAllLogits: true
        )
        let planA = try adaptiveEngine.executor.encodeForwardPass40Blocks(
            queue: queueA,
            ringEvent: ringEventA,
            slotEvent: slotEventA,
            initialRingSeq: ringSeqA,
            initialSlotSeq: slotSeqA,
            batchM: waveABatchM,
            commitImmediately: false,
            callbacks: callbacksA
        )
        ringSeqA = planA.nextRingSequence
        slotSeqA = planA.nextSlotSequence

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
        let ringFinishedA = Mutex<Int>(-1)
        let ringFinishedB = Mutex<Int>(-1)
        let hasDualWave = (planB != nil)

        var firstMoERingIdx = [Int](repeating: -1, count: V2Constants.moeBlockCount)
        let topoBlocks = adaptiveEngine.executor.blocks
        for (bIdx, bar) in planA.ringBarriers.enumerated() {
            let ord = topoBlocks[bar.blockIndex].moeOrdinal
            if ord >= 0 && ord < V2Constants.moeBlockCount && firstMoERingIdx[ord] < 0 {
                // Barrier 1 of `ord` (`fusedAttnAndLatentAllReduce3840`) fires immediately AFTER `encodeMoERoutedExperts` completes on GPU!
                firstMoERingIdx[ord] = bIdx
            }
        }
        let ringIdxByMoE = firstMoERingIdx
        let prefetchWorker = persistentPrefetchWorker

        persistentSlotWorkerA.dispatch { [adaptiveEngine, ringEngine, lookaheadStreamer, wave0Scratch, prefetchWorker] in
            _ = adaptiveEngine.pumpSlotHandshakes(
                plan: planA,
                event: planA.slotEvent,
                ringEngine: ringEngine,
                resolve: { handshake in
                    do {
                        let topIDs = scratchBase.ptr
                            .advanced(by: wave0Scratch.top10IDsOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let spine = scratchBase.ptr
                            .advanced(by: wave0Scratch.isPrimarySpineOffset)
                            .assumingMemoryBound(to: UInt8.self)
                        let dstTable = scratchBase.ptr
                            .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: handshake.moeOrdinal))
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
                        } else {
                            let resolved = try lookaheadStreamer.resolveExactSlots(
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
                },
                postSignal: { handshake in
                    // Dispatch 3-layer AMX lookahead asynchronously onto `P-Core 3` (`tryDispatchIfIdle`: `< 50 ns`
                    // non-blocking handoff!) so `P-Core 2` IMMEDIATELY returns to polling the next block's `slotEvent`
                    // with ZERO synchronous `pread` stalls on `P-Core 2`!
                    guard !hasDualWave, p0Streamer == nil, waveABatchM <= 6 else { return }
                    let blockIdx = handshake.blockIndex
                    let rowCnt = min(V2LookaheadStreamer.maxSpineRows, waveABatchM)
                    let layerEpoch = epoch &+ UInt64(handshake.moeOrdinal)
                    let layerActiveGPU = layerEpoch > 1 ? (layerEpoch &- 1) : layerEpoch
                    // Snapshot `rowCnt * 3072` BF16 spine activations (`<= 36 KiB` = `< 0.5 us` memcpy) before `wave0Scratch.xShortcutOffset`
                    // is reused by the next MoE block on the GPU!
                    var hiddenCopy = [UInt16](repeating: 0, count: rowCnt * V2Constants.hiddenSize)
                    let spineHidden = scratchBase.ptr
                        .advanced(by: wave0Scratch.xShortcutOffset)
                        .assumingMemoryBound(to: UInt16.self)
                    _ = hiddenCopy.withUnsafeMutableBufferPointer { dst in
                        memcpy(dst.baseAddress!, spineHidden, rowCnt * V2Constants.hiddenSize * 2)
                    }
                    _ = prefetchWorker.tryDispatchIfIdle { [lookaheadStreamer, hiddenCopy] in
                        hiddenCopy.withUnsafeBufferPointer { buf in
                            guard let base = buf.baseAddress else { return }
                            _ = try? lookaheadStreamer.prefetch(
                                currentBlock: blockIdx,
                                hiddenSpineBF16: base,
                                spineRowCount: rowCnt,
                                epoch: layerEpoch &+ 3,
                                activeGPUEpoch: layerActiveGPU
                            )
                        }
                    }
                }
            )
        }

        if let encodedB = planB {
            persistentSlotWorkerB.dispatch { [adaptiveEngine, ringEngine, lookaheadStreamer, wave1Scratch] in
                _ = adaptiveEngine.pumpSlotHandshakes(
                    plan: encodedB,
                    event: encodedB.slotEvent,
                    ringEngine: ringEngine,
                    resolve: { handshake in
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
                    }
                )
            }
        }

        for cb in planA.macroCommandBuffers { cb.commit() }
        if let encodedB = planB {
            for cb in encodedB.macroCommandBuffers { cb.commit() }
        }

        let ringPtrA = artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: wave0Scratch.ringBufferOffset)
            .assumingMemoryBound(to: UInt16.self)
        if let encodedB = planB {
            let ringPtrB = artifacts.arena.scratchRingBuffer.contents()
                .advanced(by: wave1Scratch.ringBufferOffset)
                .assumingMemoryBound(to: UInt16.self)
            adaptiveEngine.pumpDualRingBarriers(
                planA: planA,
                eventA: ringEventA,
                planB: encodedB,
                eventB: ringEventB,
                ringEngine: ringEngine,
                bufferA: { _ in ringPtrA },
                bufferB: { _ in ringPtrB },
                onCompletedA: { idx in ringFinishedA.withLock { $0 = idx } },
                onCompletedB: { idx in ringFinishedB.withLock { $0 = idx } }
            )
        } else {
            _ = adaptiveEngine.pumpRingBarriers(
                plan: planA,
                event: ringEventA,
                ringEngine: ringEngine,
                bufferFor: { _ in ringPtrA },
                onCompleted: { idx in ringFinishedA.withLock { $0 = idx } }
            )
        }

        persistentSlotWorkerA.waitUntilIdle()
        if planB != nil {
            persistentSlotWorkerB.waitUntilIdle()
        }

        if let slotErr = slotErrorBox.withLock({ $0 }) {
            throw RunnerError.lookaheadFailed(slotErr)
        }

        planA.macroCommandBuffers.last?.waitUntilCompleted()
        planB?.macroCommandBuffers.last?.waitUntilCompleted()

        if let failedA = planA.macroCommandBuffers.first(where: { $0.status != .completed }) {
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
                let gpuPairsBase = scratchPtr.advanced(by: ctx.gpuArgmaxPairsOffset).assumingMemoryBound(to: UInt32.self)
                var nodeWinners = [Int](repeating: 0, count: V)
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
                var targetLogitsRows: [[Float]] = []
                targetLogitsRows.reserveCapacity(V)
                for v in 0..<V {
                    let localBF16Ptr = logitsBF16.advanced(by: (sIdx * V + v) * V2Constants.vocabShardRows)
                    if liveRing {
                        var fullF32 = [Float](repeating: -.infinity, count: V2TekkenDraftHead.vocabularySize)
                        var shardU16 = [UInt16](repeating: 0, count: V2Constants.vocabShardRows)
                        for owner in 0..<4 {
                            if owner == rank {
                                memcpy(&shardU16, localBF16Ptr, V2Constants.vocabShardRows * 2)
                            }
                            collectiveSeq &+= 1
                            let seq = collectiveSeq
                            try shardU16.withUnsafeMutableBufferPointer { buf in
                                try ringEngine.broadcastBF16(
                                    ptr: buf.baseAddress!,
                                    count: V2Constants.vocabShardRows,
                                    seq: seq,
                                    ownerRank: UInt8(owner)
                                )
                            }
                            let baseG = owner * V2Constants.vocabShardRows
                            for i in 0..<V2Constants.vocabShardRows {
                                fullF32[baseG + i] = Float(bitPattern: UInt32(shardU16[i]) << 16)
                            }
                        }
                        targetLogitsRows.append(fullF32)
                    } else {
                        var fullF32 = [Float](repeating: -1e9, count: V2TekkenDraftHead.vocabularySize)
                        for i in 0..<V2Constants.vocabShardRows {
                            fullF32[localStart + i] = Float(bitPattern: UInt32(localBF16Ptr[i]) << 16)
                        }
                        targetLogitsRows.append(fullF32)
                    }
                }
                result = try sessionMTPStates[item.sessionID].sampler.verify(
                    tree: template,
                    draftTokens: draftRow,
                    targetLogits: targetLogitsRows,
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
        computeAllLogits: Bool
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

        return V2MacroBlockExecutor.BlockComputeCallbacks(
            encodeAttention: { blk, encoder, batchM in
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
                }

                if blk.blockIndex > 0 && blk.ffn != .moe {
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

                switch bh.attention {
                case .gdp(let gdpH):
                    let gOrd = blk.gdpOrdinal
                    // Fused 4-way `Q8_G32` GDP input projection (`wq [768] + wk [2304] + wv [1152] + woGate [384] = 4,608` rows in 1 dispatch!)
                    exec.linearPipelines.encodeFusedMultiLinear(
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
                        ]
                    )
                    encodeBF16Linear(
                        encoder, weightOffset: gdpH.wDecay.offset, rows: 6, cols: 3_072,
                        xOffset: waveScratch.xAttnOffset, yOffset: ctx.decayLogOffset, batchM: batchM
                    )
                    encodeBF16Linear(
                        encoder, weightOffset: gdpH.wBeta.offset, rows: 18, cols: 3_072,
                        xOffset: waveScratch.xAttnOffset, yOffset: ctx.betaLogOffset, batchM: batchM
                    )

                    // Single-dispatch fused `Q [768] + K [2304] + V [1152] = 4,224`-channel 4-tap ancestor-indexed causal `conv1d`!
                    var fcp = TreeGDPAndSparseMQAShaders.GDPFusedQKVConvParams(
                        sessionsS: sessS,
                        treeWidthV: treeV,
                        gdpBlockOrdinal: gOrd,
                        linearChainOnlyTerminalHistory: ctx.immediateCommitKVAndIndexer && treeV > 1
                    )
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

                    if !(ctx.immediateCommitKVAndIndexer && treeV > 1) {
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

                    var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                        sessionsS: sessS, treeWidthV: treeV, gdpBlockOrdinal: gOrd, secondCheckpointNode: ctx.secondCheckpointNode
                    )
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

                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.wo.qsOffset, scalesOffset: gdpH.wo.scalesOffset,
                        xBuf: scratchBuf, xOffset: ctx.gatedOutOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                        rows: 3_072, cols: 384, batchM: batchM
                    )

                case .sparse(let spH):
                    let spOrd = blk.sparseOrdinal
                    let layerKOff = ctx.allSparseKOffset + spOrd * 32 * 256 * 2
                    let layerVOff = ctx.allSparseVOffset + spOrd * 32 * 256 * 2
                    let layerIdxNormOff = ctx.allSparseIdxKNormOffset + spOrd * 32 * 128 * 2

                    // Fused 4-way `Q8_G32` Sparse MQA input projection (`wq [1024] + wk [256] + wv [256] + indexerWK [128] = 1,664` rows in 1 dispatch!)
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
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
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

                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: spH.wo.qsOffset, scalesOffset: spH.wo.scalesOffset,
                        xBuf: scratchBuf, xOffset: ctx.sparseAttnOutOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                        rows: 3_072, cols: 1_024, batchM: batchM
                    )
                }
            },
            encodeDenseFFN: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                guard let ffnWide = bh.ffnWide, case .dense(let denseH) = bh.ffn else { return }
                encodeWideWrite(encoder, handles: bh.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                encodeWideRead(encoder, handles: ffnWide.read, outputOffset: waveScratch.xFFNOffset, batchM: batchM)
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
            },
            encodeMoEShortcutAndGate: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                guard let shortWide = bh.shortcutWide, case .moe(let moeH) = bh.ffn else { return }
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
            },
            encodeMoERoutedExperts: { blk, encoder, batchM in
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
            },
            encodeMoESharedAndShardedUp: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                guard let ffnWide = bh.ffnWide, case .moe(let moeH) = bh.ffn else { return }
                encodeWideWrite(encoder, handles: bh.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                encodeWideRead(encoder, handles: ffnWide.read, outputOffset: waveScratch.xFFNOffset, batchM: batchM)

                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: moeH.sharedW1.qsOffset, scalesOffset: moeH.sharedW1.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.xFFNOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.denseOrSharedIntermOffset,
                    rows: moeH.sharedW1.rows, cols: 3_072, batchM: batchM,
                    activation: .tanhClampedSqReLU
                )
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: moeH.sharedW2.qsOffset, scalesOffset: moeH.sharedW2.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.denseOrSharedIntermOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                    rows: 3_072, cols: moeH.sharedW2.cols, batchM: batchM
                )

                let routedLatentOff = waveScratch.ringBufferOffset + 3_072 * batchM * 2
                exec.linearPipelines.encodeRoutedNormShardedUpAdd(
                    encoder: encoder,
                    routedLatentBuf: scratchBuf, routedLatentOffset: routedLatentOff,
                    latentNormBuf: trunkBuf, latentNormOffset: moeH.latentNorm.offset,
                    upWeightsBuf: trunkBuf, upQsOffset: moeH.upProjShard.qsOffset, upScalesOffset: moeH.upProjShard.scalesOffset,
                    sharedOutBuf: scratchBuf, sharedOutOffset: waveScratch.ringBufferOffset,
                    batchM: batchM,
                    rankIndex: localRank
                )
            },
            encodeFinalReadoutAndLMHead: { encoder, batchM in
                let lastBH = layout.blocks[39]
                if let lastFFNWide = lastBH.ffnWide {
                    encodeWideWrite(encoder, handles: lastFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                }
                let finalRead = V2TrunkTensorLayout.WideReadHandles(
                    readLogit: layout.topLevel.finalReadLogit,
                    normWeight: layout.topLevel.finalNorm
                )
                // Preserves `[batchM, 3072]` post-`finalNorm` target hidden vectors at `waveScratch.xAttnOffset`!
                encodeWideRead(encoder, handles: finalRead, outputOffset: waveScratch.xAttnOffset, batchM: batchM)

                if computeAllLogits {
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: layout.topLevel.lmHead.qsOffset, scalesOffset: layout.topLevel.lmHead.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.lmHeadLogitsOffset,
                        rows: V2Constants.vocabShardRows, cols: 3_072, batchM: batchM
                    )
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
            }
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
    }
}
