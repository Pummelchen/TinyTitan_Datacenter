import Foundation
import Metal
import MetalBackend
import Package

/// Compiled Metal compute pipeline collection for `NanoDistributedBackend`.
///
/// Compiles ONE unified `MTLLibrary` once per rank at startup and operates strictly on
/// persistent `MTLBuffer` + byte-offset handles (`trunkSlab`, `expertSlab`, `NanoSessionState`),
/// eliminating all per-operator `MTLLibrary` compilations, dynamic `makeBuffer` calls, and
/// CPU `[Float]` / `Data` round-trips.
public final class NanoMetalPipelines: @unchecked Sendable {
    public let wideInitFromF32PSO: MTLComputePipelineState
    public let wideReadNormF32PSO: MTLComputePipelineState
    public let wideWriteFromF32PSO: MTLComputePipelineState
    public let routerTopKBatchPSO: MTLComputePipelineState
    public let clampedReLU2PSO: MTLComputePipelineState
    public let rmsNormBatchPSO: MTLComputePipelineState
    public let layerNormBatchPSO: MTLComputePipelineState
    public let bf16RoundInplacePSO: MTLComputePipelineState
    public let bf16PackRowsPSO: MTLComputePipelineState
    public let f32ScaleInplacePSO: MTLComputePipelineState
    public let f32ZeroPSO: MTLComputePipelineState
    public let gdpNormQPSO: MTLComputePipelineState
    public let gdpNormKPSO: MTLComputePipelineState
    public let gdpReorderVPSO: MTLComputePipelineState
    public let gdpGatesPSO: MTLComputePipelineState
    public let gdpGatedNorm64PSO: MTLComputePipelineState
    public let mxfp4SlabW1PSO: MTLComputePipelineState
    public let mxfp4SlabW2ReducePSO: MTLComputePipelineState
    public let mxfp4PrefillW1PSO: MTLComputePipelineState
    public let mxfp4PrefillW2ByExpertPSO: MTLComputePipelineState
    public let mxfp4PrefillW2ReduceTokensPSO: MTLComputePipelineState
    public let mxfp4PrefillW2AccumPSO: MTLComputePipelineState
    public let indexerScoresPSO: MTLComputePipelineState
    public let indexerScoresBatchPSO: MTLComputePipelineState
    public let sparseScoresAllPSO: MTLComputePipelineState
    public let sparseSoftmaxPSO: MTLComputePipelineState
    public let sparseOutputAllPSO: MTLComputePipelineState

    public init(device: MTLDevice) throws {
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("NanoMetalPipelines: \(error)")
        }
        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw Mistral5NanoMetalError.missingFunction(name)
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.wideInitFromF32PSO = try pso("nano_wide_init_from_f32")
        self.wideReadNormF32PSO = try pso("nano_wide_read_norm_f32")
        self.wideWriteFromF32PSO = try pso("nano_wide_write_from_f32")
        self.routerTopKBatchPSO = try pso("nano_router_topk_batch")
        self.clampedReLU2PSO = try pso("nano_clamped_relu2_16")
        self.rmsNormBatchPSO = try pso("nano_rmsnorm_batch")
        self.layerNormBatchPSO = try pso("nano_layernorm_batch")
        self.bf16RoundInplacePSO = try pso("nano_bf16_round_inplace")
        self.bf16PackRowsPSO = try pso("nano_bf16_pack_rows")
        self.f32ScaleInplacePSO = try pso("nano_f32_scale_inplace")
        self.f32ZeroPSO = try pso("nano_f32_zero")
        self.gdpNormQPSO = try pso("nano_gdp_norm_q")
        self.gdpNormKPSO = try pso("nano_gdp_norm_k")
        self.gdpReorderVPSO = try pso("nano_gdp_reorder_v")
        self.gdpGatesPSO = try pso("nano_gdp_gates")
        self.gdpGatedNorm64PSO = try pso("nano_gdp_gated_norm64")
        self.mxfp4SlabW1PSO = try pso("nano_mxfp4_slab_w1")
        self.mxfp4SlabW2ReducePSO = try pso("nano_mxfp4_slab_w2_reduce")
        self.mxfp4PrefillW1PSO = try pso("nano_mxfp4_prefill_w1")
        self.mxfp4PrefillW2ByExpertPSO = try pso("nano_mxfp4_prefill_w2_by_expert")
        self.mxfp4PrefillW2ReduceTokensPSO = try pso("nano_mxfp4_prefill_w2_reduce_tokens")
        self.mxfp4PrefillW2AccumPSO = try pso("nano_mxfp4_prefill_w2_accum")
        self.indexerScoresPSO = try pso("nano_indexer_scores")
        self.indexerScoresBatchPSO = try pso("nano_indexer_scores_batch")
        self.sparseScoresAllPSO = try pso("nano_sparse_scores_all")
        self.sparseSoftmaxPSO = try pso("nano_sparse_softmax")
        self.sparseOutputAllPSO = try pso("nano_sparse_output_all")
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float nano_bf16_to_f32(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline ushort nano_f32_to_bf16(float value) {
            uint bits = as_type<uint>(value);
            uint lsb = (bits >> 16) & 1u;
            return ushort((bits + 0x7FFFu + lsb) >> 16);
        }

        inline float nano_round_bf16_f32(float value) {
            return nano_bf16_to_f32(nano_f32_to_bf16(value));
        }

        inline float nano_silu(float x) {
            return x / (1.0f + exp(-x));
        }

        inline float nano_mxfp4_lut(uint code) {
            const float table[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            return table[code & 15u];
        }

        inline float nano_e8m0_scale(uchar exponent) {
            return as_type<float>(uint(exponent) << 23);
        }

        struct NanoMXFP4SliceDesc {
            ulong slabByteOffset;
            float routingWeight;
            uint hiddenSlot;
        };

        struct NanoPrefillExpertAssign {
            ulong slabByteOffset;
            uint tokenIndex;
            float routingWeight;
        };

        struct NanoPrefillUniqueSlice {
            ulong slabByteOffset;
            uint assignStart;
            uint assignCount;
        };

        // Replicates BF16-rounded FP32 embeddings [tokens, 3072] into 3-stream BF16 wide residual [tokens, 3, 3072].
        kernel void nano_wide_init_from_f32(
            device const float* embedding [[buffer(0)]],
            device ushort* streams [[buffer(1)]],
            constant uint& tokens [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= tokens * 3072u) return;
            const uint token = gid / 3072u;
            const uint col = gid % 3072u;
            const ushort b = nano_f32_to_bf16(embedding[gid]);
            const uint base = token * 3u * 3072u + col;
            streams[base] = b;
            streams[base + 3072u] = b;
            streams[base + 6144u] = b;
        }

        // Reads 3-stream BF16 wide residual [tokens, 3, 3072], mixes with sigmoid(readLogit), RMSNorms,
        // rounds to BF16, and writes widened FP32 [tokens, 3072] directly ready for BF16 GEMV/GEMM.
        kernel void nano_wide_read_norm_f32(
            device const ushort* streams [[buffer(0)]],
            device const ushort* readLogit [[buffer(1)]],
            device const ushort* normWeight [[buffer(2)]],
            device float* output [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& eps [[buffer(5)]],
            uint token [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (token >= tokens) return;
            float factors[3];
            for (uint s = 0u; s < 3u; ++s) {
                float logit = nano_bf16_to_f32(readLogit[s]);
                factors[s] = nano_round_bf16_f32(1.0f / (1.0f + exp(-logit)));
            }
            const uint base = token * 3u * 3072u;
            float sum = 0.0f;
            for (uint col = lane; col < 3072u; col += 32u) {
                float mix = 0.0f;
                for (uint s = 0u; s < 3u; ++s) {
                    mix = fma(factors[s], nano_bf16_to_f32(streams[base + s * 3072u + col]), mix);
                }
                float rounded = nano_round_bf16_f32(mix);
                sum = fma(rounded, rounded, sum);
            }
            sum = simd_sum(sum);
            float inv = rsqrt(sum / 3072.0f + eps);
            const uint outBase = token * 3072u;
            for (uint col = lane; col < 3072u; col += 32u) {
                float mix = 0.0f;
                for (uint s = 0u; s < 3u; ++s) {
                    mix = fma(factors[s], nano_bf16_to_f32(streams[base + s * 3072u + col]), mix);
                }
                float rounded = nano_round_bf16_f32(mix);
                float w = nano_bf16_to_f32(normWeight[col]);
                output[outBase + col] = nano_round_bf16_f32(rounded * inv * w);
            }
        }

        // In-place update of 3-stream BF16 wide residual [tokens, 3, 3072] from FP32 update [tokens, 3072]
        // (matching the exact BF16 rounding point on `update` before write/retention mixing).
        kernel void nano_wide_write_from_f32(
            device ushort* streams [[buffer(0)]],
            device const float* updateF32 [[buffer(1)]],
            device const ushort* writeLogit [[buffer(2)]],
            device const ushort* retentionLogit [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& maxForget [[buffer(5)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= tokens * 3072u) return;
            const uint col = index % 3072u;
            const uint token = index / 3072u;
            const float updateVal = nano_round_bf16_f32(updateF32[index]);
            const uint base = token * 3u * 3072u + col;
            for (uint s = 0u; s < 3u; ++s) {
                float wl = nano_bf16_to_f32(writeLogit[s]);
                float w = nano_round_bf16_f32(2.0f / (1.0f + exp(-wl)));
                float rl = nano_bf16_to_f32(retentionLogit[s]);
                float ret = nano_round_bf16_f32(1.0f - maxForget / (1.0f + exp(rl)));
                float old = nano_bf16_to_f32(streams[base + s * 3072u]);
                streams[base + s * 3072u] = nano_f32_to_bf16(fma(updateVal, w, old * ret));
            }
        }

        // Exact normalized-sigmoid + bias top-10 router across `tokens` rows (`logitsStride` floats per token).
        kernel void nano_router_topk_batch(
            device const float* logits [[buffer(0)]],
            device const float* biases [[buffer(1)]],
            device int* outIDs [[buffer(2)]],
            device float* outWeights [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant uint& logitsStride [[buffer(5)]],
            uint token [[thread_position_in_grid]])
        {
            if (token >= tokens) return;
            device const float* row = logits + token * logitsStride;
            float scores[512];
            uchar selected[512];
            for (uint e = 0u; e < 512u; ++e) {
                scores[e] = 1.0f / (1.0f + exp(-row[e]));
                selected[e] = 0u;
            }
            float rawWeights[10];
            device int* ids = outIDs + token * 10u;
            device float* wts = outWeights + token * 10u;
            for (uint k = 0u; k < 10u; ++k) {
                int best = -1;
                float bestKey = -INFINITY;
                for (int e = 0; e < 512; ++e) {
                    if (selected[e] != 0u) continue;
                    float key = scores[e] + biases[e];
                    if (isnan(key)) key = INFINITY;
                    if (best < 0 || key > bestKey || (key == bestKey && e < best)) {
                        best = e;
                        bestKey = key;
                    }
                }
                selected[best] = 1u;
                ids[k] = best;
                rawWeights[k] = scores[best];
            }
            float sum = 0.0f;
            for (uint k = 0u; k < 10u; ++k) sum += rawWeights[k];
            for (uint k = 0u; k < 10u; ++k) {
                wts[k] = (rawWeights[k] / sum) * 3.16f;
            }
        }

        kernel void nano_clamped_relu2_16(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            const float value = x[index];
            const float clamped = 16.0f * tanh(value * (1.0f / 16.0f));
            if (isnan(clamped)) {
                y[index] = clamped;
                return;
            }
            const float r = max(0.0f, clamped);
            y[index] = r * r;
        }

        kernel void nano_rmsnorm_batch(
            device const float* x [[buffer(0)]],
            device const ushort* weight [[buffer(1)]],
            device float* y [[buffer(2)]],
            constant uint& dim [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& eps [[buffer(5)]],
            uint token [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (token >= tokens) return;
            const uint base = token * dim;
            float sum = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                float v = x[base + i];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            float inv = rsqrt(sum / float(dim) + eps);
            for (uint i = lane; i < dim; i += 32u) {
                y[base + i] = x[base + i] * inv * nano_bf16_to_f32(weight[i]);
            }
        }

        kernel void nano_layernorm_batch(
            device const float* x [[buffer(0)]],
            device const ushort* weight [[buffer(1)]],
            device const ushort* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant uint& dim [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            constant float& eps [[buffer(6)]],
            constant uint& inStride [[buffer(7)]],
            uint token [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (token >= tokens) return;
            const uint inBase = token * inStride;
            const uint outBase = token * dim;
            float sum = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                sum += x[inBase + i];
            }
            sum = simd_sum(sum);
            float mean = sum / float(dim);
            float varSum = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                float d = x[inBase + i] - mean;
                varSum = fma(d, d, varSum);
            }
            varSum = simd_sum(varSum);
            float inv = rsqrt(varSum / float(dim) + eps);
            for (uint i = lane; i < dim; i += 32u) {
                float v = (x[inBase + i] - mean) * inv * nano_bf16_to_f32(weight[i])
                    + nano_bf16_to_f32(bias[i]);
                y[outBase + i] = nano_round_bf16_f32(v);
            }
        }

        kernel void nano_bf16_round_inplace(
            device float* x [[buffer(0)]],
            constant uint& n [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= n) return;
            x[gid] = nano_round_bf16_f32(x[gid]);
        }

        kernel void nano_bf16_pack_rows(
            device const float* x [[buffer(0)]],
            device ushort* y [[buffer(1)]],
            constant uint& cols [[buffer(2)]],
            constant uint& rows [[buffer(3)]],
            constant uint& inStride [[buffer(4)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rows * cols) return;
            const uint r = gid / cols;
            const uint c = gid % cols;
            y[gid] = nano_f32_to_bf16(x[r * inStride + c]);
        }

        kernel void nano_f32_scale_inplace(
            device float* x [[buffer(0)]],
            constant float& scale [[buffer(1)]],
            constant uint& cols [[buffer(2)]],
            constant uint& rows [[buffer(3)]],
            constant uint& stride [[buffer(4)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rows * cols) return;
            const uint r = gid / cols;
            const uint c = gid % cols;
            const uint idx = r * stride + c;
            x[idx] = nano_round_bf16_f32(x[idx]) * scale;
        }

        kernel void nano_f32_zero(
            device float* x [[buffer(0)]],
            constant uint& n [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= n) return;
            x[gid] = 0.0f;
        }

        // --- GDP Kernels (32-lane SIMD-parallelized) ---
        kernel void nano_gdp_norm_q(
            device const float* q [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= 6u) return;
            const uint base = head * 128u;
            float sum = 0.0f;
            for (uint d = lane; d < 128u; d += 32u) {
                float v = q[base + d];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            float scale = rsqrt(sum + 1e-6f) * rsqrt(128.0f);
            for (uint d = lane; d < 128u; d += 32u) {
                out[base + d] = q[base + d] * scale;
            }
        }

        kernel void nano_gdp_norm_k(
            device const float* k [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint index [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (index >= 18u) return;
            const uint head = index / 3u;
            const uint hh = index % 3u;
            const uint srcBase = index * 128u;
            const uint dstBase = (hh * 6u + head) * 128u;
            float sum = 0.0f;
            for (uint d = lane; d < 128u; d += 32u) {
                float v = k[srcBase + d];
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            float scale = rsqrt(sum + 1e-6f);
            for (uint d = lane; d < 128u; d += 32u) {
                out[dstBase + d] = k[srcBase + d] * scale;
            }
        }

        kernel void nano_gdp_reorder_v(
            device const float* v [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= 18u * 64u) return;
            const uint index = gid / 64u;
            const uint d = gid % 64u;
            const uint head = index / 3u;
            const uint hh = index % 3u;
            out[(hh * 6u + head) * 64u + d] = v[index * 64u + d];
        }

        kernel void nano_gdp_gates(
            device const float* decayLogits [[buffer(0)]],
            device const float* betaLogits [[buffer(1)]],
            device const ushort* aLog [[buffer(2)]],
            device const ushort* dtBias [[buffer(3)]],
            device float* decay [[buffer(4)]],
            device float* beta [[buffer(5)]],
            uint head [[thread_position_in_grid]])
        {
            if (head >= 6u) return;
            float a = nano_bf16_to_f32(aLog[head]);
            float x = decayLogits[head] + nano_bf16_to_f32(dtBias[head]);
            float sp = x > 20.0f ? x : log(1.0f + exp(x));
            float g = -exp(a) * sp;
            decay[head] = exp(g);
            decay[6u + head] = 1.0f;
            decay[12u + head] = 1.0f;
            for (uint t = 0u; t < 3u; ++t) {
                beta[t * 6u + head] = 1.0f / (1.0f + exp(-betaLogits[head * 3u + t]));
            }
        }

        kernel void nano_gdp_gated_norm64(
            device const float* y [[buffer(0)]],
            device const float* gate [[buffer(1)]],
            device const ushort* weight [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant float& eps [[buffer(4)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= 6u) return;
            const uint base = head * 64u;
            const float v0 = y[base + lane] * nano_silu(gate[base + lane]);
            const float v1 = y[base + lane + 32u] * nano_silu(gate[base + lane + 32u]);
            float sum = fma(v0, v0, v1 * v1);
            sum = simd_sum(sum);
            float inv = rsqrt(sum / 64.0f + eps);
            out[base + lane] = nano_round_bf16_f32(v0 * inv * nano_bf16_to_f32(weight[base + lane]));
            out[base + lane + 32u] = nano_round_bf16_f32(v1 * inv * nano_bf16_to_f32(weight[base + lane + 32u]));
        }

        // --- Slab-Indexed Native MXFP4 Expert Kernels (Zero CPU memcpy, threadgroup SRAM x-cache + 2-wave readiness!) ---
        // Decode W1 + clamped squared-ReLU directly from `expertSlab + desc[slot].slabByteOffset` into `hidden[desc.hiddenSlot * 1024 + localRow]`.
        kernel void nano_mxfp4_slab_w1(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* x [[buffer(2)]],
            device float* hidden [[buffer(3)]],
            constant uint& xStride [[buffer(4)]],
            constant uint& descCount [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            threadgroup float xShared[768];
            for (uint idx = tid; idx < 768u; idx += 128u) {
                xShared[idx] = x[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row = tgid * 4u + simd_id;
            if (row >= descCount * 1024u) return;
            const uint slot = row / 1024u;
            const uint localRow = row % 1024u;
            const NanoMXFP4SliceDesc d = descs[slot];
            device const uchar* record = slab + d.slabByteOffset;
            const uint base = localRow * 24u * 17u;
            float acc = 0.0f;
            if (simd_lane < 24u) {
                const uint block = simd_lane;
                const uint offset = base + block * 17u;
                const float scale = nano_e8m0_scale(record[offset + 16u]);
                const uint xBase = block * 32u;
                for (uint j = 0u; j < 16u; j += 4u) {
                    const uchar b0 = record[offset + j + 0u];
                    const uchar b1 = record[offset + j + 1u];
                    const uchar b2 = record[offset + j + 2u];
                    const uchar b3 = record[offset + j + 3u];
                    acc = fma(nano_mxfp4_lut(uint(b0 & 15u)) * scale, xShared[xBase + (j + 0u) * 2u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b0 >> 4)) * scale, xShared[xBase + (j + 0u) * 2u + 1u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b1 & 15u)) * scale, xShared[xBase + (j + 1u) * 2u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b1 >> 4)) * scale, xShared[xBase + (j + 1u) * 2u + 1u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b2 & 15u)) * scale, xShared[xBase + (j + 2u) * 2u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b2 >> 4)) * scale, xShared[xBase + (j + 2u) * 2u + 1u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b3 & 15u)) * scale, xShared[xBase + (j + 3u) * 2u], acc);
                    acc = fma(nano_mxfp4_lut(uint(b3 >> 4)) * scale, xShared[xBase + (j + 3u) * 2u + 1u], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                const float clamped = 16.0f * tanh(acc * (1.0f / 16.0f));
                const float r = max(0.0f, clamped);
                hidden[d.hiddenSlot * 1024u + localRow] = r * r;
            }
        }

        // Decode W2 + canonical top-10 weighted latent reduction directly from `expertSlab`.
        kernel void nano_mxfp4_slab_w2_reduce(
            device const uchar* slab [[buffer(0)]],
            device const NanoMXFP4SliceDesc* descs [[buffer(1)]],
            device const float* hidden [[buffer(2)]],
            device float* latentOut [[buffer(3)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row = tgid * 4u + simd_id;
            if (row >= 768u) return;
            const uint block = simd_lane;
            const uint base = 417792u + row * 32u * 17u;
            const uint blockOff = base + block * 17u;
            float acc = 0.0f;
            for (uint slot = 0u; slot < 10u; ++slot) {
                const NanoMXFP4SliceDesc d = descs[slot];
                device const uchar* rec = slab + d.slabByteOffset + blockOff;
                const float scale = nano_e8m0_scale(rec[16u]);
                device const float* hPtr = hidden + slot * 1024u + block * 32u;
                float hx[32];
                for (uint u = 0u; u < 32u; ++u) hx[u] = hPtr[u];
                float dot = 0.0f;
                for (uint j = 0u; j < 16u; j += 4u) {
                    const uchar b0 = rec[j + 0u];
                    const uchar b1 = rec[j + 1u];
                    const uchar b2 = rec[j + 2u];
                    const uchar b3 = rec[j + 3u];
                    dot = fma(nano_mxfp4_lut(uint(b0 & 15u)) * scale, hx[(j + 0u) * 2u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b0 >> 4)) * scale, hx[(j + 0u) * 2u + 1u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b1 & 15u)) * scale, hx[(j + 1u) * 2u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b1 >> 4)) * scale, hx[(j + 1u) * 2u + 1u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b2 & 15u)) * scale, hx[(j + 2u) * 2u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b2 >> 4)) * scale, hx[(j + 2u) * 2u + 1u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b3 & 15u)) * scale, hx[(j + 3u) * 2u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b3 >> 4)) * scale, hx[(j + 3u) * 2u + 1u], dot);
                }
                acc = fma(d.routingWeight, dot, acc);
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                latentOut[row] = acc;
            }
        }

        // 4-Token-Tiled Expert-Major Batch-Prefill W1: reads each 816 KiB expert slice ONCE per 4 routed tokens!
        kernel void nano_mxfp4_prefill_w1(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillUniqueSlice* slices [[buffer(1)]],
            device const NanoPrefillExpertAssign* assigns [[buffer(2)]],
            device const float* downGateBatch [[buffer(3)]],
            device float* hiddenOut [[buffer(4)]],
            constant uint& numSlices [[buffer(5)]],
            constant uint& downGateStride [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint sliceIdx = tgid.y;
            const uint localRow = tgid.x * 4u + simd_id;
            if (sliceIdx >= numSlices || localRow >= 1024u) return;
            const NanoPrefillUniqueSlice s = slices[sliceIdx];
            if (s.assignCount == 0u) return;
            device const uchar* record = slab + s.slabByteOffset;
            const uint rowBase = localRow * 24u * 17u;
            const bool active = simd_lane < 24u;
            const uint block = simd_lane;
            const uint offset = rowBase + block * 17u;
            const uint xBase = block * 32u;

            for (uint h = 0u; h < s.assignCount; h += 4u) {
                const uint rem = min(4u, s.assignCount - h);
                const uint a0 = s.assignStart + h;
                const uint t0 = assigns[a0].tokenIndex;
                const uint t1 = (rem > 1u) ? assigns[a0 + 1u].tokenIndex : t0;
                const uint t2 = (rem > 2u) ? assigns[a0 + 2u].tokenIndex : t0;
                const uint t3 = (rem > 3u) ? assigns[a0 + 3u].tokenIndex : t0;
                device const float* x0 = downGateBatch + t0 * downGateStride + xBase;
                device const float* x1 = downGateBatch + t1 * downGateStride + xBase;
                device const float* x2 = downGateBatch + t2 * downGateStride + xBase;
                device const float* x3 = downGateBatch + t3 * downGateStride + xBase;

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                if (active) {
                    const float scale = nano_e8m0_scale(record[offset + 16u]);
                    for (uint j = 0u; j < 16u; ++j) {
                        const uchar b = record[offset + j];
                        const float l0 = nano_mxfp4_lut(uint(b & 15u));
                        const float l1 = nano_mxfp4_lut(uint(b >> 4));
                        const uint j0 = j * 2u;
                        const uint j1 = j0 + 1u;
                        acc0 = fma(l0 * scale, x0[j0], acc0);
                        acc0 = fma(l1 * scale, x0[j1], acc0);
                        if (rem > 1u) {
                            acc1 = fma(l0 * scale, x1[j0], acc1);
                            acc1 = fma(l1 * scale, x1[j1], acc1);
                        }
                        if (rem > 2u) {
                            acc2 = fma(l0 * scale, x2[j0], acc2);
                            acc2 = fma(l1 * scale, x2[j1], acc2);
                        }
                        if (rem > 3u) {
                            acc3 = fma(l0 * scale, x3[j0], acc3);
                            acc3 = fma(l1 * scale, x3[j1], acc3);
                        }
                    }
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    float c0 = 16.0f * tanh(acc0 * (1.0f / 16.0f));
                    if (!isnan(c0)) { float r = max(0.0f, c0); c0 = r * r; }
                    hiddenOut[a0 * 1024u + localRow] = c0;
                    if (rem > 1u) {
                        float c1 = 16.0f * tanh(acc1 * (1.0f / 16.0f));
                        if (!isnan(c1)) { float r = max(0.0f, c1); c1 = r * r; }
                        hiddenOut[(a0 + 1u) * 1024u + localRow] = c1;
                    }
                    if (rem > 2u) {
                        float c2 = 16.0f * tanh(acc2 * (1.0f / 16.0f));
                        if (!isnan(c2)) { float r = max(0.0f, c2); c2 = r * r; }
                        hiddenOut[(a0 + 2u) * 1024u + localRow] = c2;
                    }
                    if (rem > 3u) {
                        float c3 = 16.0f * tanh(acc3 * (1.0f / 16.0f));
                        if (!isnan(c3)) { float r = max(0.0f, c3); c3 = r * r; }
                        hiddenOut[(a0 + 3u) * 1024u + localRow] = c3;
                    }
                }
            }
        }

        // 4-Token-Tiled Expert-Major Batch-Prefill W2: computes `[assignIdx, 768]` reading W2 weights ONCE per 4 hits!
        kernel void nano_mxfp4_prefill_w2_by_expert(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillUniqueSlice* slices [[buffer(1)]],
            device const float* hiddenIn [[buffer(2)]],
            device float* assignLatentOut [[buffer(3)]],
            constant uint& numSlices [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint sliceIdx = tgid.y;
            const uint row = tgid.x * 4u + simd_id;
            if (sliceIdx >= numSlices || row >= 768u) return;
            const NanoPrefillUniqueSlice s = slices[sliceIdx];
            if (s.assignCount == 0u) return;
            device const uchar* record = slab + s.slabByteOffset;
            const uint block = simd_lane;
            const uint offset = 417792u + row * 32u * 17u + block * 17u;
            const uint xBase = block * 32u;

            for (uint h = 0u; h < s.assignCount; h += 4u) {
                const uint rem = min(4u, s.assignCount - h);
                const uint a0 = s.assignStart + h;
                device const float* h0 = hiddenIn + a0 * 1024u + xBase;
                device const float* h1 = (rem > 1u) ? (hiddenIn + (a0 + 1u) * 1024u + xBase) : h0;
                device const float* h2 = (rem > 2u) ? (hiddenIn + (a0 + 2u) * 1024u + xBase) : h0;
                device const float* h3 = (rem > 3u) ? (hiddenIn + (a0 + 3u) * 1024u + xBase) : h0;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const float scale = nano_e8m0_scale(record[offset + 16u]);
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    const float l0 = nano_mxfp4_lut(uint(b & 15u));
                    const float l1 = nano_mxfp4_lut(uint(b >> 4));
                    const uint j0 = j * 2u;
                    const uint j1 = j0 + 1u;
                    d0 = fma(l0 * scale, h0[j0], d0);
                    d0 = fma(l1 * scale, h0[j1], d0);
                    if (rem > 1u) {
                        d1 = fma(l0 * scale, h1[j0], d1);
                        d1 = fma(l1 * scale, h1[j1], d1);
                    }
                    if (rem > 2u) {
                        d2 = fma(l0 * scale, h2[j0], d2);
                        d2 = fma(l1 * scale, h2[j1], d2);
                    }
                    if (rem > 3u) {
                        d3 = fma(l0 * scale, h3[j0], d3);
                        d3 = fma(l1 * scale, h3[j1], d3);
                    }
                }
                d0 = simd_sum(d0);
                d1 = simd_sum(d1);
                d2 = simd_sum(d2);
                d3 = simd_sum(d3);
                if (simd_lane == 0u) {
                    assignLatentOut[a0 * 768u + row] = d0;
                    if (rem > 1u) assignLatentOut[(a0 + 1u) * 768u + row] = d1;
                    if (rem > 2u) assignLatentOut[(a0 + 2u) * 768u + row] = d2;
                    if (rem > 3u) assignLatentOut[(a0 + 3u) * 768u + row] = d3;
                }
            }
        }

        // Canonical top-10 slot-order reduction from `assignLatentIn` (`[N * 10, 768]`) into `latentBatchOut` (`[N, 768]`).
        kernel void nano_mxfp4_prefill_w2_reduce_tokens(
            device const NanoPrefillExpertAssign* assigns [[buffer(0)]],
            device const uint* tokenAssignIndices [[buffer(1)]],
            device const float* assignLatentIn [[buffer(2)]],
            device float* latentBatchOut [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint row = gid.x;
            const uint token = gid.y;
            if (token >= tokens || row >= 768u) return;
            float acc = 0.0f;
            const uint baseSlot = token * 10u;
            for (uint slot = 0u; slot < 10u; ++slot) {
                const uint aIdx = tokenAssignIndices[baseSlot + slot];
                acc = fma(assigns[aIdx].routingWeight, assignLatentIn[aIdx * 768u + row], acc);
            }
            latentBatchOut[token * 768u + row] = acc;
        }

        // Batch-prefill canonical top-10 W2 + weighted reduction per token (`tokenAssignIndices[token * 10 + slot]`).
        kernel void nano_mxfp4_prefill_w2_accum(
            device const uchar* slab [[buffer(0)]],
            device const NanoPrefillExpertAssign* assigns [[buffer(1)]],
            device const uint* tokenAssignIndices [[buffer(2)]],
            device const float* hiddenIn [[buffer(3)]],
            device float* latentBatchOut [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint token = tgid.y;
            const uint row = tgid.x * 4u + simd_id;
            if (token >= tokens || row >= 768u) return;
            const uint block = simd_lane;
            const uint base = 417792u + row * 32u * 17u;
            float acc = 0.0f;
            for (uint slot = 0u; slot < 10u; ++slot) {
                const uint aIdx = tokenAssignIndices[token * 10u + slot];
                const NanoPrefillExpertAssign a = assigns[aIdx];
                device const uchar* record = slab + a.slabByteOffset;
                const uint offset = base + block * 17u;
                const float scale = nano_e8m0_scale(record[offset + 16u]);
                const uint xBase = aIdx * 1024u + block * 32u;
                float dot = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    dot = fma(nano_mxfp4_lut(uint(b & 15u)) * scale, hiddenIn[xBase + j * 2u], dot);
                    dot = fma(nano_mxfp4_lut(uint(b >> 4)) * scale, hiddenIn[xBase + j * 2u + 1u], dot);
                }
                acc = fma(a.routingWeight, dot, acc);
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                latentBatchOut[token * 768u + row] = acc;
            }
        }

        // --- DSA Indexer & Sparse MQA Kernels (32-lane SIMD-parallelized!) ---
        kernel void nano_indexer_scores(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const float* weights [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint index = tgid * 4u + simd_id;
            if (index >= count) return;
            const uint keyBase = index * 128u;
            const float k0 = nano_bf16_to_f32(keys[keyBase + lane]);
            const float k1 = nano_bf16_to_f32(keys[keyBase + lane + 32u]);
            const float k2 = nano_bf16_to_f32(keys[keyBase + lane + 64u]);
            const float k3 = nano_bf16_to_f32(keys[keyBase + lane + 96u]);
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                const uint qBase = head * 128u;
                float dot = q[qBase + lane] * k0;
                dot = fma(q[qBase + lane + 32u], k1, dot);
                dot = fma(q[qBase + lane + 64u], k2, dot);
                dot = fma(q[qBase + lane + 96u], k3, dot);
                dot = simd_sum(dot);
                result = fma(weights[head], dot, result);
            }
            if (lane == 0u) {
                scores[index] = result;
            }
        }

        // 2D batched causal indexer scores across `tokens` queries x `maxKeyCount` keys (`scores[t * maxKeyCount + keyIdx]`).
        kernel void nano_indexer_scores_batch(
            device const float* qBatch [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const float* fusedProjBatch [[buffer(2)]],
            device const uint* visibleKeyCounts [[buffer(3)]],
            device float* scoresBatch [[buffer(4)]],
            constant uint& maxKeyCount [[buffer(5)]],
            constant uint& tokens [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint token = tgid.y;
            const uint keyIdx = tgid.x * 4u + simd_id;
            if (token >= tokens || keyIdx >= maxKeyCount) return;
            const uint vis = visibleKeyCounts[token];
            if (keyIdx >= vis) {
                if (lane == 0u) scoresBatch[token * maxKeyCount + keyIdx] = -INFINITY;
                return;
            }
            const uint keyBase = keyIdx * 128u;
            const float k0 = nano_bf16_to_f32(keys[keyBase + lane]);
            const float k1 = nano_bf16_to_f32(keys[keyBase + lane + 32u]);
            const float k2 = nano_bf16_to_f32(keys[keyBase + lane + 64u]);
            const float k3 = nano_bf16_to_f32(keys[keyBase + lane + 96u]);
            device const float* q = qBatch + token * 512u;
            device const float* w = fusedProjBatch + token * 1668u + 1664u;
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                const uint qBase = head * 128u;
                float dot = q[qBase + lane] * k0;
                dot = fma(q[qBase + lane + 32u], k1, dot);
                dot = fma(q[qBase + lane + 64u], k2, dot);
                dot = fma(q[qBase + lane + 96u], k3, dot);
                dot = simd_sum(dot);
                result = fma(w[head], dot, result);
            }
            if (lane == 0u) {
                scoresBatch[token * maxKeyCount + keyIdx] = result;
            }
        }

        // 32-lane SIMD-parallelized sparse MQA score dot-product (4 positions per 128-thread TG).
        kernel void nano_sparse_scores_all(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant float& scale [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint gid = tgid * 4u + simd_id;
            if (gid >= heads * count) return;
            const uint head = gid / count;
            const uint pos = gid % count;
            const uint qBase = head * 256u;
            const uint kBase = pos * 256u;
            float dot = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) {
                dot = fma(q[qBase + d], nano_bf16_to_f32(keys[kBase + d]), dot);
            }
            dot = simd_sum(dot);
            if (lane == 0u) {
                scores[gid] = dot * scale;
            }
        }

        // 32-lane SIMD-parallelized softmax + LSE (1 SIMD group of 32 threads per head).
        kernel void nano_sparse_softmax(
            device float* scores [[buffer(0)]],
            constant uint& count [[buffer(1)]],
            device float* lse [[buffer(2)]],
            constant uint& heads [[buffer(3)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (head >= heads) return;
            const uint base = head * count;
            float localMax = -INFINITY;
            for (uint pos = lane; pos < count; pos += 32u) {
                localMax = max(localMax, scores[base + pos]);
            }
            const float maximum = simd_max(localMax);
            float localSum = 0.0f;
            for (uint pos = lane; pos < count; pos += 32u) {
                float v = exp(scores[base + pos] - maximum);
                scores[base + pos] = v;
                localSum += v;
            }
            const float sum = simd_sum(localSum);
            if (lane == 0u) {
                lse[head] = maximum + log(sum);
            }
            const float invSum = 1.0f / sum;
            for (uint pos = lane; pos < count; pos += 32u) {
                scores[base + pos] *= invSum;
            }
        }

        // 32-lane SIMD-parallelized sparse MQA V-reduction (1 SIMD group of 32 threads per `(head, d)` output).
        kernel void nano_sparse_output_all(
            device const float* weights [[buffer(0)]],
            device const ushort* values [[buffer(1)]],
            device float* output [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant uint& heads [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint head = tgid.y;
            const uint d = tgid.x * 4u + simd_id;
            if (head >= heads || d >= 256u) return;
            float acc = 0.0f;
            device const float* wHead = weights + head * count;
            for (uint pos = lane; pos < count; pos += 32u) {
                acc = fma(
                    wHead[pos],
                    nano_bf16_to_f32(values[pos * 256u + d]),
                    acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                output[head * 256u + d] = acc;
            }
        }
        """
}
