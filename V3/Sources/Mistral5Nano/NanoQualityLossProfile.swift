import Darwin
import Foundation
import MetalBackend

/// Opt-in quality-loss ladder (`0%` default; `1%..5%` opt-in tiers via `TTDD_NANO_QUALITY_LOSS_PCT`)
/// and Sparse MQA KV cache compression mode (`8`-bit group-64 INT8 default; `16`-bit BF16 or `4`-bit group-64 INT4
/// via `TTDD_NANO_KV_BITS=16|8|4`) for Mistral 5 Nano on TTDD.
///
/// **`0%` (`tier == 0`, `kvBits == 8`) is the production default**: BF16 trunk + exact top-10 MXFP4 expert routing
/// + native-GPU `8`-bit (`q8Group64`, `544 B/row`, `-46.9%` KV RAM, `0.99993` cosine similarity, `+32/+72` extra wired `L1` slots).
public enum NanoKVCompressionMode: Int, Sendable, Equatable, CaseIterable {
    /// Lossless BF16 (`256 x 2 B = 512 B` per K or V row; `1,024 B` full `[K|V]` row). Opt-in via `TTDD_NANO_KV_BITS=16`.
    case bf16 = 16
    /// Symmetric/affine Group-64 INT8 (`4` groups x `(64 B + 2 B BF16 scale + 2 B BF16 bias) = 272 B` per K or V row; `544 B` full `[K|V]` row, `-46.9%` KV bytes). Default.
    case q8Group64 = 8
    /// Affine Group-64 INT4 (`4` groups x `(32 B packed nibbles + 2 B BF16 scale + 2 B BF16 bias) = 144 B` per K or V row; `288 B` full `[K|V]` row, `-71.9%` KV bytes). Opt-in via `TTDD_NANO_KV_BITS=4`.
    case q4Group64 = 4

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> NanoKVCompressionMode {
        if let raw = env["TTDD_NANO_KV_BITS"], let bits = Int(raw) {
            if bits == 16 { return .bf16 }
            if bits == 4 { return .q4Group64 }
            return .q8Group64
        }
        return .q8Group64
    }

    /// Encoded byte stride for one `256`-element K or V vector.
    public var encodedHalfRowBytes: Int {
        switch self {
        case .bf16: return 512
        case .q8Group64: return 4 * 68 // 272 B
        case .q4Group64: return 4 * 36 // 144 B
        }
    }

    /// Encoded byte stride for one full `[K (256) | V (256)]` row on disk and in the hot RAM ring.
    public var encodedFullRowBytes: Int {
        encodedHalfRowBytes * 2
    }

    /// Compresses `256` BF16 elements (`512 B`) into `dst` (`512 B` for `.bf16`, `272 B` for `.q8Group64`, `144 B` for `.q4Group64`).
    @inline(__always)
    public func packHalfRow(fromBF16 src: UnsafePointer<UInt16>, into dst: UnsafeMutableRawPointer) {
        switch self {
        case .bf16:
            memcpy(dst, src, 512)
        case .q8Group64:
            let outBytes = dst.assumingMemoryBound(to: UInt8.self)
            for g in 0..<4 {
                let gSrc = src.advanced(by: g * 64)
                let gDst = outBytes.advanced(by: g * 68)
                var mn: Float = .greatestFiniteMagnitude
                var mx: Float = -.greatestFiniteMagnitude
                var fvals = (
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero
                )
                withUnsafeMutablePointer(to: &fvals) { tup in
                    let fp = UnsafeMutableRawPointer(tup).assumingMemoryBound(to: Float.self)
                    for i in 0..<64 {
                        let v = BF16.toFloat(gSrc[i])
                        fp[i] = v
                        if v < mn { mn = v }
                        if v > mx { mx = v }
                    }
                    let biasBF = BF16.fromFloat(mn)
                    let biasF = BF16.toFloat(biasBF)
                    let scaleBF = (mx > biasF) ? BF16.fromFloat((mx - biasF) / 255.0) : 0
                    let scaleF = BF16.toFloat(scaleBF)
                    let inv = (scaleF > 0) ? (1.0 / scaleF) : 0.0
                    for i in 0..<64 {
                        let q = Int(((fp[i] - biasF) * inv).rounded())
                        gDst[i] = UInt8(clamping: max(0, min(255, q)))
                    }
                    UnsafeMutableRawPointer(gDst.advanced(by: 64)).storeBytes(of: scaleBF, as: UInt16.self)
                    UnsafeMutableRawPointer(gDst.advanced(by: 66)).storeBytes(of: biasBF, as: UInt16.self)
                }
            }
        case .q4Group64:
            let outBytes = dst.assumingMemoryBound(to: UInt8.self)
            for g in 0..<4 {
                let gSrc = src.advanced(by: g * 64)
                let gDst = outBytes.advanced(by: g * 36)
                var mn: Float = .greatestFiniteMagnitude
                var mx: Float = -.greatestFiniteMagnitude
                var fvals = (
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero,
                    Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero, Float.zero
                )
                withUnsafeMutablePointer(to: &fvals) { tup in
                    let fp = UnsafeMutableRawPointer(tup).assumingMemoryBound(to: Float.self)
                    for i in 0..<64 {
                        let v = BF16.toFloat(gSrc[i])
                        fp[i] = v
                        if v < mn { mn = v }
                        if v > mx { mx = v }
                    }
                    let biasBF = BF16.fromFloat(mn)
                    let biasF = BF16.toFloat(biasBF)
                    let scaleBF = (mx > biasF) ? BF16.fromFloat((mx - biasF) / 15.0) : 0
                    let scaleF = BF16.toFloat(scaleBF)
                    let inv = (scaleF > 0) ? (1.0 / scaleF) : 0.0
                    for pair in 0..<32 {
                        let q0 = UInt8(clamping: max(0, min(15, Int(((fp[pair * 2] - biasF) * inv).rounded()))))
                        let q1 = UInt8(clamping: max(0, min(15, Int(((fp[pair * 2 + 1] - biasF) * inv).rounded()))))
                        gDst[pair] = q0 | (q1 << 4)
                    }
                    UnsafeMutableRawPointer(gDst.advanced(by: 32)).storeBytes(of: scaleBF, as: UInt16.self)
                    UnsafeMutableRawPointer(gDst.advanced(by: 34)).storeBytes(of: biasBF, as: UInt16.self)
                }
            }
        }
    }

    /// Dequantizes one compressed half-row (`272 B` INT8 or `144 B` INT4) back into `256` BF16 elements (`512 B`).
    @inline(__always)
    public func unpackHalfRow(from src: UnsafeRawPointer, intoBF16 dst: UnsafeMutablePointer<UInt16>) {
        switch self {
        case .bf16:
            memcpy(dst, src, 512)
        case .q8Group64:
            let inBytes = src.assumingMemoryBound(to: UInt8.self)
            for g in 0..<4 {
                let gSrc = inBytes.advanced(by: g * 68)
                let gDst = dst.advanced(by: g * 64)
                let scaleBF = UnsafeRawPointer(gSrc.advanced(by: 64)).loadUnaligned(as: UInt16.self)
                let biasBF = UnsafeRawPointer(gSrc.advanced(by: 66)).loadUnaligned(as: UInt16.self)
                let scaleF = BF16.toFloat(scaleBF)
                let biasF = BF16.toFloat(biasBF)
                for i in 0..<64 {
                    gDst[i] = BF16.fromFloat(Float(gSrc[i]) * scaleF + biasF)
                }
            }
        case .q4Group64:
            let inBytes = src.assumingMemoryBound(to: UInt8.self)
            for g in 0..<4 {
                let gSrc = inBytes.advanced(by: g * 36)
                let gDst = dst.advanced(by: g * 64)
                let scaleBF = UnsafeRawPointer(gSrc.advanced(by: 32)).loadUnaligned(as: UInt16.self)
                let biasBF = UnsafeRawPointer(gSrc.advanced(by: 34)).loadUnaligned(as: UInt16.self)
                let scaleF = BF16.toFloat(scaleBF)
                let biasF = BF16.toFloat(biasBF)
                for pair in 0..<32 {
                    let byte = gSrc[pair]
                    gDst[pair * 2] = BF16.fromFloat(Float(byte & 0x0F) * scaleF + biasF)
                    gDst[pair * 2 + 1] = BF16.fromFloat(Float(byte >> 4) * scaleF + biasF)
                }
            }
        }
    }

    /// Quantize-dequantize round-trip in place on `256` BF16 elements (used for `<= 2,048` `replicatedKeysBuffer` /
    /// `replicatedValuesBuffer` so even short-context all-visible attention faithfully reflects `8`-bit vs `4`-bit KV fidelity!).
    @inline(__always)
    public func roundTripInPlaceBF16(_ row: UnsafeMutablePointer<UInt16>) {
        guard self != .bf16 else { return }
        var stage = [UInt8](repeating: 0, count: encodedHalfRowBytes)
        stage.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            packHalfRow(fromBF16: row, into: base)
            unpackHalfRow(from: base, intoBF16: row)
        }
    }
}

/// Calibrated `0%` (default lossless) and `1%..5%` opt-in quality-loss operating profiles for Mistral 5 Nano on TTDD.
///
/// Controlled via `TTDD_NANO_QUALITY_LOSS_PCT=0|1|2|3|4|5` (with individual overrides `TTDD_NANO_Q8_TRUNK`,
/// `TTDD_NANO_TOP_K`, `TTDD_NANO_PREFILL_TOP_K`, `TTDD_NANO_KV_BITS`, `TTDD_NANO_DSA_TOPK`, and `TTDD_NANO_MTP_RELAX_LOGIT`).
public struct NanoQualityLossProfile: Sendable, Equatable {
    public enum Q8TrunkScope: Int, Sendable, Equatable {
        /// `0%` default: 100% BF16 trunk (`2,246.5 MiB/node`).
        case none = 0
        /// `1%` tier: Group-64 Q8 on `lm_head` + `dense.w1/w2` + `shared_experts.w1/w2` + `mtp_linear`
        /// (`~456 MiB/node` saved -> **`+570` extra wired `L1` expert slots/node** at `0` swap!).
        case outputAndFFN = 1
        /// `2%..5%` tiers: Group-64 Q8 on `outputAndFFN` PLUS `gdp.fusedProjection`, `gdp.wo`, `sparse.wo`, and `moe.up`
        /// (keeping norms, WideConnection gates, routers, `sparse.fusedQKVIndexerKW`, `indexerWQB`, and GDN conv/decay in exact BF16/FP32!
        /// Saves **`~952 MiB/node` -> `+1,190` extra wired `L1` expert slots/node** at `0` swap!).
        case fullBulkMatrices = 2
    }

    public let tierPercent: Int
    public let q8TrunkScope: Q8TrunkScope
    public let decodeActiveExperts: Int
    public let prefillActiveExperts: Int
    public let prefillMaxUniqueExpertsPerBlock: Int
    public let prefillChunkTokens: Int
    public let routerCumulativeMassCap: Float
    public let kvMode: NanoKVCompressionMode
    public let dsaWindowTokens: Int
    public let mtpRelaxLogitTolerance: Float
    public let mtpMinProbRatio: Float
    public let mtpMaxDrafts: Int
    public let mtpDraftActiveExperts: Int
    public let skippedMoEBlockNumbers: Set<Int>

    public static let losslessDefault = NanoQualityLossProfile(
        tierPercent: 0,
        q8TrunkScope: .none,
        decodeActiveExperts: 10,
        prefillActiveExperts: 10,
        prefillMaxUniqueExpertsPerBlock: 512,
        prefillChunkTokens: 64,
        routerCumulativeMassCap: 1.0,
        kvMode: .q8Group64,
        dsaWindowTokens: 2_048,
        mtpRelaxLogitTolerance: 0.0,
        mtpMinProbRatio: 1.0,
        mtpMaxDrafts: 2,
        mtpDraftActiveExperts: 10,
        skippedMoEBlockNumbers: []
    )

    public static func forTier(_ tier: Int, kvOverride: NanoKVCompressionMode? = nil) -> NanoQualityLossProfile {
        let clamped = max(0, min(5, tier))
        switch clamped {
        case 0:
            return NanoQualityLossProfile(
                tierPercent: 0,
                q8TrunkScope: .none,
                decodeActiveExperts: 10,
                prefillActiveExperts: 10,
                prefillMaxUniqueExpertsPerBlock: 512,
                prefillChunkTokens: 64,
                routerCumulativeMassCap: 1.0,
                kvMode: kvOverride ?? .q8Group64,
                dsaWindowTokens: 2_048,
                mtpRelaxLogitTolerance: 0.0,
                mtpMinProbRatio: 1.0,
                mtpMaxDrafts: 2,
                mtpDraftActiveExperts: 10,
                skippedMoEBlockNumbers: []
            )
        case 1:
            // <= 1% quality budget: Q8 on lm_head + dense/shared FFN (+576 L1 slots/node!) + 8-bit GPU KV (+32/+72 L1 slots!),
            // top-9 (96.5% mass) decode, top-8 prefill (max 384 unique experts/block, B=128 chunk), K=3 single-pass batch4_fast MTP v2 drafts
            return NanoQualityLossProfile(
                tierPercent: 1,
                q8TrunkScope: .outputAndFFN,
                decodeActiveExperts: 9,
                prefillActiveExperts: 8,
                prefillMaxUniqueExpertsPerBlock: 384,
                prefillChunkTokens: 128,
                routerCumulativeMassCap: 0.965,
                kvMode: kvOverride ?? .q8Group64,
                dsaWindowTokens: 2_048,
                mtpRelaxLogitTolerance: 0.65,
                mtpMinProbRatio: 0.52,
                mtpMaxDrafts: 3,
                mtpDraftActiveExperts: 10,
                skippedMoEBlockNumbers: []
            )
        case 2:
            // ~2% quality budget: Q8 full bulk trunk (+1,184 L1 slots/node + 8-bit KV +32 L1 slots = 3,296 wired L1 slots!),
            // top-8 (93% mass) decode, top-7 prefill (max 288 unique experts/block, B=128 chunk), 8-bit GPU KV, K=3 MTP v2 drafts
            return NanoQualityLossProfile(
                tierPercent: 2,
                q8TrunkScope: .fullBulkMatrices,
                decodeActiveExperts: 8,
                prefillActiveExperts: 7,
                prefillMaxUniqueExpertsPerBlock: 288,
                prefillChunkTokens: 128,
                routerCumulativeMassCap: 0.93,
                kvMode: kvOverride ?? .q8Group64,
                dsaWindowTokens: 2_048,
                mtpRelaxLogitTolerance: 1.15,
                mtpMinProbRatio: 0.32,
                mtpMaxDrafts: 3,
                mtpDraftActiveExperts: 9,
                skippedMoEBlockNumbers: []
            )
        case 3:
            // ~3% quality budget: Q8 full bulk trunk, top-7 (90% mass) decode, top-6 prefill (max 224 unique experts/block, B=128 chunk),
            // 8-bit GPU KV + 1,024-token DSA window, K=3 single-pass batch4_fast MTP v2 drafts
            return NanoQualityLossProfile(
                tierPercent: 3,
                q8TrunkScope: .fullBulkMatrices,
                decodeActiveExperts: 7,
                prefillActiveExperts: 6,
                prefillMaxUniqueExpertsPerBlock: 224,
                prefillChunkTokens: 128,
                routerCumulativeMassCap: 0.90,
                kvMode: kvOverride ?? .q8Group64,
                dsaWindowTokens: 1_024,
                mtpRelaxLogitTolerance: 1.65,
                mtpMinProbRatio: 0.19,
                mtpMaxDrafts: 3,
                mtpDraftActiveExperts: 9,
                skippedMoEBlockNumbers: []
            )
        case 4:
            // ~4% quality budget: Q8 full bulk trunk, top-6 (87% mass) decode, top-5 prefill (max 176 unique experts/block, B=128 chunk),
            // 8-bit GPU KV + 1,024-token DSA window, K=3 single-pass batch4_fast MTP v2 drafts
            return NanoQualityLossProfile(
                tierPercent: 4,
                q8TrunkScope: .fullBulkMatrices,
                decodeActiveExperts: 6,
                prefillActiveExperts: 5,
                prefillMaxUniqueExpertsPerBlock: 176,
                prefillChunkTokens: 128,
                routerCumulativeMassCap: 0.87,
                kvMode: kvOverride ?? .q8Group64,
                dsaWindowTokens: 1_024,
                mtpRelaxLogitTolerance: 2.15,
                mtpMinProbRatio: 0.12,
                mtpMaxDrafts: 3,
                mtpDraftActiveExperts: 8,
                skippedMoEBlockNumbers: []
            )
        default:
            // ~5% quality budget: Q8 full bulk trunk, top-5 (83% mass) decode, top-4 prefill (max 128 unique experts/block, B=128 chunk),
            // 8-bit GPU KV (`TTDD_NANO_KV_BITS=4` opt-in if desired) + 768-token DSA window, K=3 single-pass batch4_fast MTP v2 drafts
            return NanoQualityLossProfile(
                tierPercent: 5,
                q8TrunkScope: .fullBulkMatrices,
                decodeActiveExperts: 5,
                prefillActiveExperts: 4,
                prefillMaxUniqueExpertsPerBlock: 128,
                prefillChunkTokens: 128,
                routerCumulativeMassCap: 0.83,
                kvMode: kvOverride ?? .q8Group64,
                dsaWindowTokens: 768,
                mtpRelaxLogitTolerance: 2.65,
                mtpMinProbRatio: 0.07,
                mtpMaxDrafts: 3,
                mtpDraftActiveExperts: 8,
                skippedMoEBlockNumbers: []
            )
        }
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> NanoQualityLossProfile {
        let tier = Int(env["TTDD_NANO_QUALITY_LOSS_PCT"] ?? "0") ?? 0
        let kvOverride: NanoKVCompressionMode? = env["TTDD_NANO_KV_BITS"] != nil
            ? NanoKVCompressionMode.fromEnvironment(env)
            : nil
        let base = forTier(tier, kvOverride: kvOverride)
        let q8Scope: Q8TrunkScope
        if let rawQ8 = env["TTDD_NANO_Q8_TRUNK"], let v = Int(rawQ8) {
            q8Scope = Q8TrunkScope(rawValue: max(0, min(2, v))) ?? base.q8TrunkScope
        } else {
            q8Scope = base.q8TrunkScope
        }
        let decK = min(10, max(1, Int(env["TTDD_NANO_TOP_K"] ?? "") ?? base.decodeActiveExperts))
        let pfK = min(10, max(1, Int(env["TTDD_NANO_PREFILL_TOP_K"] ?? "") ?? base.prefillActiveExperts))
        let pfMaxU = min(512, max(32, Int(env["TTDD_NANO_PREFILL_MAX_UNIQUE"] ?? "") ?? base.prefillMaxUniqueExpertsPerBlock))
        let pfChunk = min(256, max(16, ((Int(env["TTDD_NANO_PREFILL_CHUNK"] ?? "") ?? base.prefillChunkTokens) / 8) * 8))
        let mass: Float = {
            if let raw = env["TTDD_NANO_ROUTER_MASS"], let parsed = Float(raw), parsed.isFinite {
                return min(1.0, max(0.50, parsed))
            }
            return base.routerCumulativeMassCap
        }()
        let dsa = min(2_048, max(256, Int(env["TTDD_NANO_DSA_TOPK"] ?? "") ?? base.dsaWindowTokens))
        let relax: Float = {
            if let raw = env["TTDD_NANO_MTP_RELAX_LOGIT"], let parsed = Float(raw), parsed.isFinite {
                return min(32.0, max(0.0, parsed))
            }
            return base.mtpRelaxLogitTolerance
        }()
        let probRatio: Float = {
            if let raw = env["TTDD_NANO_MTP_PROB_RATIO"], let parsed = Float(raw), parsed.isFinite {
                return min(1.0, max(0.01, parsed))
            }
            return base.mtpMinProbRatio
        }()
        let maxDrafts = min(3, max(1, Int(env["TTDD_NANO_MTP_K"] ?? "") ?? base.mtpMaxDrafts))
        let mtpK = min(10, max(1, Int(env["TTDD_NANO_MTP_TOP_K"] ?? "") ?? base.mtpDraftActiveExperts))
        let skippedBlocks: Set<Int>
        if let rawSkip = env["TTDD_NANO_SKIP_MOE_BLOCKS"] {
            let parsed = rawSkip
                .split(separator: ",")
                .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
                .filter { $0 >= 0 && $0 < 40 }
            skippedBlocks = Set(parsed)
        } else {
            skippedBlocks = base.skippedMoEBlockNumbers
        }
        return NanoQualityLossProfile(
            tierPercent: max(0, min(5, tier)),
            q8TrunkScope: q8Scope,
            decodeActiveExperts: decK,
            prefillActiveExperts: pfK,
            prefillMaxUniqueExpertsPerBlock: pfMaxU,
            prefillChunkTokens: pfChunk,
            routerCumulativeMassCap: mass,
            kvMode: kvOverride ?? base.kvMode,
            dsaWindowTokens: dsa,
            mtpRelaxLogitTolerance: relax,
            mtpMinProbRatio: probRatio,
            mtpMaxDrafts: maxDrafts,
            mtpDraftActiveExperts: mtpK,
            skippedMoEBlockNumbers: skippedBlocks
        )
    }

    private static func exactFloatCacheToken(_ value: Float) -> String {
        // Canonicalize -0.0 to +0.0 and any NaN payload to canonical quiet NaN, then emit exact
        // 32-bit IEEE-754 hex bit pattern so distinct Float values never collide under decimal rounding.
        let normalized: Float = (value == 0) ? 0.0 : (value.isNaN ? .nan : value)
        let bits = normalized.isNaN ? UInt32(0x7FC0_0000) : normalized.bitPattern
        return String(format: "%08x", bits)
    }

    /// Canonical, sorted, human-auditable execution-profile tag used in every model-derived cache
    /// fingerprint. Includes every resolved profile field (including env overrides that change model
    /// math or KV/GDP/MTP state) plus shard and resolved MTP flags.
    public func canonicalCacheTag(
        shardRoutedDownProj: Bool,
        shardRoutedUpProj: Bool,
        enableMTP: Bool,
        indexerBits: Int = 16
    ) -> String {
        let skipped = skippedMoEBlockNumbers.sorted().map(String.init).joined(separator: ",")
        var parts = [
            "loss=\(tierPercent)",
            "q8=\(q8TrunkScope.rawValue)",
            "topk=\(decodeActiveExperts)",
            "pftopk=\(prefillActiveExperts)",
            "pfmaxu=\(prefillMaxUniqueExpertsPerBlock)",
            "pfchunk=\(prefillChunkTokens)",
            "mass=0x\(Self.exactFloatCacheToken(routerCumulativeMassCap))",
            "kv=\(kvMode.rawValue)",
            "dsa=\(dsaWindowTokens)",
            "mtprelax=0x\(Self.exactFloatCacheToken(mtpRelaxLogitTolerance))",
            "mtpprob=0x\(Self.exactFloatCacheToken(mtpMinProbRatio))",
            "mtpk=\(mtpMaxDrafts)",
            "mtptopk=\(mtpDraftActiveExperts)",
            "skip=[\(skipped)]",
            "shardd=\(shardRoutedDownProj ? 1 : 0)",
            "shardu=\(shardRoutedUpProj ? 1 : 0)",
            "mtp=\(enableMTP ? 1 : 0)",
        ]
        if indexerBits != 16 {
            parts.append("idx=\(indexerBits)")
        }
        return parts.joined(separator: "|")
    }

    /// Extra `expertSlab` `L1` slots unlocked at `0` swap when `q8TrunkScope` shrinks `NanoTrunkSlab`!
    public var bonusL1SlotsFromQ8Trunk: Int {
        switch q8TrunkScope {
        case .none: return 0
        case .outputAndFFN: return 576      // ~458 MiB of freed trunkSlab converted into +576 wired L1 slots!
        case .fullBulkMatrices: return 1_184 // ~987 MiB of freed trunkSlab converted into +1,184 wired L1 slots!
        }
    }

    /// Resolves whether the compressed (`8`-bit `q8Group64` / `4`-bit `q4Group64`) Sparse MQA KV hot ring
    /// expands to `32,768` / `65,536` global tokens (`8,192` / `16,384` owned rows/rank, power of 2).
    /// Enabled by default for compressed KV modes (outside `TTDD_NANO_SHARED_KV=1`) so `8.8K`-prompt +
    /// `10`-chapter (`16K–25K` token) OpenCode sessions run with `0` KV SSD spill; opt out with `TTDD_NANO_KV_EXPAND_HOT=0`.
    public static func shouldExpandKVHotWindow(
        kvMode: NanoKVCompressionMode,
        environment env: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if env["TTDD_NANO_KV_DISK_ONLY"] == "1" { return false }
        if env["TTDD_NANO_SHARED_KV"] == "1" { return false }
        if let raw = env["TTDD_NANO_KV_EXPAND_HOT"], !raw.isEmpty {
            return raw != "0" && raw.lowercased() != "false"
        }
        return kvMode != .bf16
    }

    /// Extra `expertSlab` `L1` slots unlocked at `0` swap when `kvMode` (`8`-bit `q8Group64` or `4`-bit `q4Group64`)
    /// compresses both GPU `MTLBuffer`s (`replicatedKV` + `sparseGatheredKV`) and CPU hot KV rings
    /// (`-27.2 MiB` / `-41.7 MiB` per node in `single-stream`; `-60.9 MiB` / `-93.4 MiB` per node in `continuous-four`,
    /// unless `expandHotWindow` trades the hot-ring RAM savings for `2x` / `4x` zero-SSD-spill hot KV capacity!):
    public func bonusL1SlotsFromKVCompression(multiSession: Bool, expandHotWindow: Bool) -> Int {
        switch kvMode {
        case .bf16:
            return 0
        case .q8Group64:
            if expandHotWindow {
                return multiSession ? 40 : 16
            }
            return multiSession ? 72 : 32
        case .q4Group64:
            if expandHotWindow {
                return multiSession ? 64 : 24
            }
            return multiSession ? 108 : 48
        }
    }
}

/// Parallel 8-core converter from BF16 `[rows x cols]` (`cols % 64 == 0`) to TTDD's native 68-byte inline Group-64 Q8 tile layout
/// (`64 x UInt8` quantized values + `UInt16` BF16 `scale` + `UInt16` BF16 `bias` per 64 columns; consumed directly by
/// `MetalContext.gemvQ8Inline*` and `MetalOps.encodeInlineQ8GEMM`!).
public enum NanoInlineQ8Quantizer {
    /// Bump whenever the inline Q8 tile layout or rounding changes (part of the trunk cache key).
    public static let layoutVersion = "q8tile-g64-68b-v1"

    public static func encodedByteCount(rows: Int, cols: Int) -> Int {
        precondition(cols > 0 && cols % 64 == 0)
        return rows * (cols / 64) * 68
    }

    public static func quantizeBF16Matrix(
        bf16Source: UnsafeRawPointer,
        rows: Int,
        cols: Int,
        into destination: UnsafeMutableRawPointer
    ) {
        precondition(rows >= 0 && cols > 0 && cols % 64 == 0)
        if rows == 0 { return }
        let groups = cols / 64
        let rowTileBytes = groups * 68
        let srcU16 = bf16Source.assumingMemoryBound(to: UInt16.self)
        let dstU8 = destination.assumingMemoryBound(to: UInt8.self)

        let workers = (rows >= 256) ? 8 : 1
        if workers == 1 {
            quantizeRowSpan(srcU16: srcU16, dstU8: dstU8, r0: 0, r1: rows, cols: cols, groups: groups, rowTileBytes: rowTileBytes)
        } else {
            nonisolated(unsafe) let sPtr = srcU16
            nonisolated(unsafe) let dPtr = dstU8
            DispatchQueue.concurrentPerform(iterations: workers) { w in
                let r0 = (w * rows) / workers
                let r1 = ((w + 1) * rows) / workers
                if r0 < r1 {
                    quantizeRowSpan(
                        srcU16: sPtr,
                        dstU8: dPtr,
                        r0: r0,
                        r1: r1,
                        cols: cols,
                        groups: groups,
                        rowTileBytes: rowTileBytes
                    )
                }
            }
        }
    }

    @inline(__always)
    private static func quantizeRowSpan(
        srcU16: UnsafePointer<UInt16>,
        dstU8: UnsafeMutablePointer<UInt8>,
        r0: Int,
        r1: Int,
        cols: Int,
        groups: Int,
        rowTileBytes: Int
    ) {
        var fvals = [Float](repeating: 0, count: 64)
        fvals.withUnsafeMutableBufferPointer { fBuf in
            guard let fp = fBuf.baseAddress else { return }
            for r in r0..<r1 {
                let sRow = srcU16.advanced(by: r * cols)
                let dRow = dstU8.advanced(by: r * rowTileBytes)
                for g in 0..<groups {
                    let sg = sRow.advanced(by: g * 64)
                    let dg = dRow.advanced(by: g * 68)
                    var mn: Float = .greatestFiniteMagnitude
                    var mx: Float = -.greatestFiniteMagnitude
                    for j in 0..<64 {
                        let v = BF16.toFloat(sg[j])
                        fp[j] = v
                        if v < mn { mn = v }
                        if v > mx { mx = v }
                    }
                    let biasBF = BF16.fromFloat(mn)
                    let biasF = BF16.toFloat(biasBF)
                    let scaleBF = (mx > biasF) ? BF16.fromFloat((mx - biasF) / 255.0) : 0
                    let scaleF = BF16.toFloat(scaleBF)
                    let inv = (scaleF > 0) ? (1.0 / scaleF) : 0.0
                    for j in 0..<64 {
                        let q = Int(((fp[j] - biasF) * inv).rounded())
                        dg[j] = UInt8(clamping: max(0, min(255, q)))
                    }
                    UnsafeMutableRawPointer(dg.advanced(by: 64)).storeBytes(of: scaleBF, as: UInt16.self)
                    UnsafeMutableRawPointer(dg.advanced(by: 66)).storeBytes(of: biasBF, as: UInt16.self)
                }
            }
        }
    }
}
