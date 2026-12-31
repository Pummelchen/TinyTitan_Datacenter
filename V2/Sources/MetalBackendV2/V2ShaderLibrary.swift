import Foundation
import Metal

/// Startup-compiled Metal 3.1 shader library for `TTDD v2` (`HyperPipe-MoE`).
/// All V2 Metal kernels are embedded as Swift source strings so headless CLI builds on
/// GUI-less `node1`–`node4` succeed without relying on external `xcrun metal` `.metallib` bundles.
public final class V2ShaderLibrary: @unchecked Sendable {
    public let device: MTLDevice
    public let library: MTLLibrary

    public static let bootstrapSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    inline float v2_bf16_to_f32(ushort bits) {
        return as_type<float>(uint(bits) << 16);
    }

    inline ushort v2_f32_to_bf16_rne(float val) {
        uint bits = as_type<uint>(val);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            return ushort((bits >> 16) | 0x0040u);
        }
        uint lsb = (bits >> 16) & 1u;
        return ushort((bits + 0x7FFFu + lsb) >> 16);
    }

    inline float v2_e8m0_scale(uchar e) {
        return as_type<float>(uint(e) << 23);
    }

    inline float4 v2_bf16x4_to_f32(ulong packed64) {
        return float4(
            as_type<float>(uint(ushort(packed64 & 0xFFFFul)) << 16),
            as_type<float>(uint(ushort((packed64 >> 16) & 0xFFFFul)) << 16),
            as_type<float>(uint(ushort((packed64 >> 32) & 0xFFFFul)) << 16),
            as_type<float>(uint(ushort((packed64 >> 48) & 0xFFFFul)) << 16)
        );
    }

    kernel void v2_copy_bandwidth_probe(
        device const uint4* src [[buffer(0)]],
        device uint4*       dst [[buffer(1)]],
        constant uint&      countVec4 [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < countVec4) {
            dst[gid] = src[gid];
        }
    }

    // Exact NemoChonk 3-stream BF16 wide residual read + RMSNorm(3072, eps=1e-5) (`Section 6.1.C.4`)
    kernel void v2_wide_read_norm_bf16(
        device const ushort* streams    [[buffer(0)]], // [M, 3, 3072]
        device const ushort* readLogit  [[buffer(1)]], // [3]
        device const ushort* normWeight [[buffer(2)]], // [3072]
        device ushort*       output     [[buffer(3)]], // [M, 3072]
        constant uint&       tokens     [[buffer(4)]],
        constant float&      eps        [[buffer(5)]],
        uint token [[threadgroup_position_in_grid]],
        uint lane  [[thread_index_in_threadgroup]]
    ) {
        // The norm reduction is a 32-lane SIMD reduction.  If a caller
        // supplies a wider threadgroup, only its first SIMD group participates;
        // extra groups must not compute independent partial norms.
        if (token >= tokens || lane >= 32u) return;
        float factors[3];
        for (uint s = 0u; s < 3u; ++s) {
            const float logit = v2_bf16_to_f32(readLogit[s]);
            factors[s] = v2_bf16_to_f32(v2_f32_to_bf16_rne(1.0f / (1.0f + precise::exp(-logit))));
        }
        const uint base = token * 3u * 3072u;
        float sum = 0.0f;
        for (uint col = lane; col < 3072u; col += 32u) {
            float mix = 0.0f;
            for (uint s = 0u; s < 3u; ++s) {
                mix = fma(factors[s], v2_bf16_to_f32(streams[base + s * 3072u + col]), mix);
            }
            const float r = v2_bf16_to_f32(v2_f32_to_bf16_rne(mix));
            sum = fma(r, r, sum);
        }
        sum = simd_sum(sum);
        const float inv = rsqrt(sum * (1.0f / 3072.0f) + eps);
        for (uint col = lane; col < 3072u; col += 32u) {
            float mix = 0.0f;
            for (uint s = 0u; s < 3u; ++s) {
                mix = fma(factors[s], v2_bf16_to_f32(streams[base + s * 3072u + col]), mix);
            }
            const float r = v2_bf16_to_f32(v2_f32_to_bf16_rne(mix));
            const float w = v2_bf16_to_f32(normWeight[col]);
            output[token * 3072u + col] = v2_f32_to_bf16_rne(r * inv * w);
        }
    }

    // Exact NemoChonk 3-stream BF16 wide residual in-place write + retention update (`Section 6.1.C.4`)
    kernel void v2_wide_write_inplace_bf16(
        device ushort*       streams        [[buffer(0)]], // [M, 3, 3072] updated in-place
        device const ushort* update         [[buffer(1)]], // [M, 3072]
        device const ushort* writeLogit     [[buffer(2)]], // [3]
        device const ushort* retentionLogit [[buffer(3)]], // [3]
        constant uint&       tokens         [[buffer(4)]],
        constant float&      maxForget      [[buffer(5)]],
        uint index [[thread_position_in_grid]]
    ) {
        if (index >= tokens * 3072u) return;
        const uint col   = index % 3072u;
        const uint token = index / 3072u;
        const float uVal = v2_bf16_to_f32(update[index]);
        const uint base  = token * 3u * 3072u;
        for (uint s = 0u; s < 3u; ++s) {
            const float wl = v2_bf16_to_f32(writeLogit[s]);
            const float rl = v2_bf16_to_f32(retentionLogit[s]);
            const float w  = v2_bf16_to_f32(v2_f32_to_bf16_rne(2.0f / (1.0f + precise::exp(-wl))));
            const float r  = v2_bf16_to_f32(v2_f32_to_bf16_rne(1.0f - maxForget / (1.0f + precise::exp(rl))));
            const float oldVal = v2_bf16_to_f32(streams[base + s * 3072u + col]);
            streams[base + s * 3072u + col] = v2_f32_to_bf16_rne(fma(uVal, w, oldVal * r));
        }
    }
    """

    public init(device: MTLDevice, extraSources: [String] = []) throws {
        self.device = device
        let combined = ([Self.bootstrapSource] + extraSources).joined(separator: "\n\n")
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        self.library = try device.makeLibrary(source: combined, options: options)
    }
}
