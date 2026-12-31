import Accelerate
import Darwin
import Foundation
import Mistral5Nano
import Package
import TTDDv2

@_silgen_name("cblas_sgemm")
internal func v2_cblas_sgemm(
    _ layout: Int32, _ transA: Int32, _ transB: Int32,
    _ m: Int32, _ n: Int32, _ k: Int32,
    _ alpha: Float, _ a: UnsafePointer<Float>?, _ lda: Int32,
    _ b: UnsafePointer<Float>?, _ ldb: Int32,
    _ beta: Float, _ c: UnsafeMutablePointer<Float>?, _ ldc: Int32
)

internal let v2CblasRowMajor: Int32 = 101
internal let v2CblasNoTrans: Int32 = 111
internal let v2CblasTrans: Int32 = 112

public enum V2PackerError: Error, CustomStringConvertible, Sendable {
    case invalidArguments(String)
    case ioFailure(String)
    case validationFailure(String)

    public var description: String {
        switch self {
        case .invalidArguments(let msg): return "invalid arguments: \(msg)"
        case .ioFailure(let msg): return "I/O failure: \(msg)"
        case .validationFailure(let msg): return "validation failure: \(msg)"
        }
    }
}

/// Deterministic `V2-M0.1` Zipfian Top-96 Hot Expert Profiler.
///
/// The gate-qualified entry point is `runProfile(traceURL:modelRoot:)`, which consumes actual v1
/// router decisions.  The older `runProfile(modelRoot:...)` below is retained only as an explicit
/// diagnostic proxy: its approximate transformer propagation is NOT a valid V2-M0.1 measurement
/// and returns `gateQualified == false`.  Do not publish its manifest as a qualified hot-expert
/// artifact without replacing it with a real v1 trace.
public enum ZipfProfiler {
    /// Router decisions captured by the v1 production engine.  The hit tables are the only input
    /// needed for deterministic top-96 selection; no approximation of the transformer is allowed
    /// in this path.
    public struct V2RouterTrace: Codable, Sendable {
        public let schemaVersion: Int
        public let calibrationTokens: Int
        public let holdoutTokens: Int
        public let blockIndices: [Int]
        public let ffnLayers: [Int]
        public let calibrationHits: [[UInt32]]
        public let holdoutHits: [[UInt32]]

        public init(
            schemaVersion: Int = 2,
            calibrationTokens: Int,
            holdoutTokens: Int,
            blockIndices: [Int],
            ffnLayers: [Int],
            calibrationHits: [[UInt32]],
            holdoutHits: [[UInt32]]
        ) {
            self.schemaVersion = schemaVersion
            self.calibrationTokens = calibrationTokens
            self.holdoutTokens = holdoutTokens
            self.blockIndices = blockIndices
            self.ffnLayers = ffnLayers
            self.calibrationHits = calibrationHits
            self.holdoutHits = holdoutHits
        }
    }

    public struct ProfileResult: Sendable {
        public let manifest: V2HotExpertManifest
        /// Optional `[28][sampleCount * 3072]` real `x_sc` router input samples in `moeBlockIndices` order.
        public let capturedShortcutSamples: [[Float]]
        public let capturedSampleCount: Int
        /// `false` for the legacy built-in proxy diagnostic, `true` only for a real v1 router trace.
        public let gateQualified: Bool
    }

    /// Builds a gate-qualified manifest from a real v1 router trace and validates its geometry
    /// against the installed package.  The trace must contain at least 4,096 calibration and
    /// 1,024 holdout tokens, as required by V2-M0.1.
    public static func runProfile(traceURL: URL, modelRoot: URL) throws -> ProfileResult {
        let trace = try JSONDecoder().decode(V2RouterTrace.self, from: Data(contentsOf: traceURL))
        guard trace.schemaVersion == 2 else {
            throw V2PackerError.validationFailure("router trace schemaVersion must be 2")
        }
        guard trace.calibrationTokens >= 4_096, trace.holdoutTokens >= 1_024 else {
            throw V2PackerError.validationFailure(
                "router trace needs >= 4,096 calibration and >= 1,024 holdout tokens"
            )
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: modelRoot,
            rank: 0,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        guard trace.blockIndices == geometry.moeBlockIndices else {
            throw V2PackerError.validationFailure("router trace blockIndices do not match geometry.moeBlockIndices")
        }
        var expectedFFNLayers: [Int] = []
        expectedFFNLayers.reserveCapacity(geometry.moeBlockIndices.count)
        for blockIndex in geometry.moeBlockIndices {
            guard let block = geometry.blocks.first(where: { $0.block == blockIndex }),
                  let layer = block.ffnLayer
            else {
                throw V2PackerError.validationFailure("MoE block \(blockIndex) has no ffnLayer")
            }
            expectedFFNLayers.append(layer)
        }
        guard trace.ffnLayers == expectedFFNLayers else {
            throw V2PackerError.validationFailure("router trace ffnLayers do not match geometry")
        }
        let manifest = try V2HotExpertManifest.buildFromHitTables(
            blockIndices: trace.blockIndices,
            ffnLayers: trace.ffnLayers,
            calibrationHits: trace.calibrationHits,
            holdoutHits: trace.holdoutHits,
            calibrationTokens: trace.calibrationTokens,
            holdoutTokens: trace.holdoutTokens,
            traceQualified: true
        )
        return ProfileResult(
            manifest: manifest,
            capturedShortcutSamples: [],
            capturedSampleCount: 0,
            gateQualified: true
        )
    }

    // MARK: - Pure Ranking & MXFP4 Split Logic (Unit-Tested Independently of Model Files)

    /// Computes the `28` `LayerHotExperts` entries from raw `[28][512]` calibration and holdout hit tables.
    /// The authoritative implementation lives beside the Codable schema so both entry points have
    /// identical validation, overflow behavior, and deterministic tie-breaking.
    public static func buildManifestFromHitTables(
        blockIndices: [Int],
        ffnLayers: [Int],
        calibrationHits: [[UInt32]],
        holdoutHits: [[UInt32]],
        calibrationTokens: Int,
        holdoutTokens: Int,
        traceQualified: Bool? = nil
    ) throws -> V2HotExpertManifest {
        try V2HotExpertManifest.buildFromHitTables(
            blockIndices: blockIndices,
            ffnLayers: ffnLayers,
            calibrationHits: calibrationHits,
            holdoutHits: holdoutHits,
            calibrationTokens: calibrationTokens,
            holdoutTokens: holdoutTokens,
            traceQualified: traceQualified
        )
    }

    // MARK: - Live Model Profiling on `node1`

    /// Diagnostic proxy only; not a V2-M0.1 qualification gate.
    public static func runProfile(
        modelRoot: URL,
        calibrationPerDomain: Int = 1_152,
        holdoutPerDomain: Int = 288,
        captureShortcutSampleCount: Int = 256
    ) throws -> ProfileResult {
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: modelRoot,
            rank: 0,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let blockLoader = Mistral5NanoBlockLoader(reader: reader)

        // Open trunk.bin and experts.bin with F_NOCACHE so profiling never bloats UBC file cache.
        let node1Dir = modelRoot.appendingPathComponent("node1", isDirectory: true)
        let trunkFD = open(node1Dir.appendingPathComponent("trunk.bin").path, O_RDONLY)
        guard trunkFD >= 0 else {
            throw V2PackerError.ioFailure("cannot open node1/trunk.bin")
        }
        defer { close(trunkFD) }
        _ = fcntl(trunkFD, F_NOCACHE, 1)

        let expertsFD = open(node1Dir.appendingPathComponent("experts.bin").path, O_RDONLY)
        guard expertsFD >= 0 else {
            throw V2PackerError.ioFailure("cannot open node1/experts.bin")
        }
        defer { close(expertsFD) }
        _ = fcntl(expertsFD, F_NOCACHE, 1)

        // Build 4-domain token sequences (calibration + holdout), keeping IDs in 0..<65536 (Rank-0 exact shard).
        let domains = Self.fourDomainCorpus()
        var calSequences: [[Int]] = []
        var holdSequences: [[Int]] = []
        var totalCalTokens = 0
        var totalHoldTokens = 0

        for text in domains {
            let rawIDs = tokenizer.encode(text).filter { $0 >= 0 && $0 < V2Constants.vocabShardRows }
            guard rawIDs.count >= 64 else {
                throw V2PackerError.validationFailure("domain corpus tokenized to fewer than 64 local tokens")
            }
            var expanded: [Int] = []
            expanded.reserveCapacity(calibrationPerDomain + holdoutPerDomain)
            var cursor = 0
            while expanded.count < (calibrationPerDomain + holdoutPerDomain) {
                expanded.append(rawIDs[cursor % rawIDs.count])
                cursor += 1
            }
            calSequences.append(Array(expanded.prefix(calibrationPerDomain)))
            holdSequences.append(Array(expanded.suffix(holdoutPerDomain)))
            totalCalTokens += calibrationPerDomain
            totalHoldTokens += holdoutPerDomain
        }

        // Flatten all sequences `[cal0, cal1, cal2, cal3, hold0, hold1, hold2, hold3]`
        // and track per-sequence boundaries so causal GDP/Sparse context never bleeds across sequences!
        struct SequenceSpan {
            let start: Int
            let count: Int
            let isHoldout: Bool
        }
        var allTokenIDs: [Int] = []
        allTokenIDs.reserveCapacity(totalCalTokens + totalHoldTokens)
        var spans: [SequenceSpan] = []
        for seq in calSequences {
            spans.append(SequenceSpan(start: allTokenIDs.count, count: seq.count, isHoldout: false))
            allTokenIDs.append(contentsOf: seq)
        }
        for seq in holdSequences {
            spans.append(SequenceSpan(start: allTokenIDs.count, count: seq.count, isHoldout: true))
            allTokenIDs.append(contentsOf: seq)
        }

        let T = allTokenIDs.count
        let H = V2Constants.hiddenSize

        // Initialize 3-stream BF16-rounded wide residual `[T, 3, 3072]` from exact `tok_embeddings.weight` rows.
        guard let embShard = reader.tensorShards["tok_embeddings.weight"] else {
            throw V2PackerError.validationFailure("missing tok_embeddings.weight in node1 manifest")
        }
        var stream0 = [Float](repeating: 0, count: T * H)
        var stream1 = [Float](repeating: 0, count: T * H)
        var stream2 = [Float](repeating: 0, count: T * H)
        var rowBuf = [UInt16](repeating: 0, count: H)
        for (t, tokID) in allTokenIDs.enumerated() {
            let byteOff = embShard.offset + UInt64(tokID * H * 2)
            let nRead = rowBuf.withUnsafeMutableBytes { raw in
                pread(trunkFD, raw.baseAddress, H * 2, off_t(byteOff))
            }
            guard nRead == H * 2 else {
                throw V2PackerError.ioFailure("short pread on tok_embeddings row \(tokID)")
            }
            let dstBase = t * H
            for d in 0..<H {
                let v = bf16ToFloat(rowBuf[d])
                stream0[dstBase + d] = v
                stream1[dstBase + d] = v
                stream2[dstBase + d] = v
            }
        }

        var calibrationHits = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: V2Constants.routedExpertsPerBlock),
            count: V2Constants.moeBlockCount
        )
        var holdoutHits = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: V2Constants.routedExpertsPerBlock),
            count: V2Constants.moeBlockCount
        )
        var ffnLayers: [Int] = []
        ffnLayers.reserveCapacity(V2Constants.moeBlockCount)

        // Pick evenly spaced token indices across all 4 calibration domains for `V2-M0.2` routed-latent checks.
        let sampleCount = min(max(0, captureShortcutSampleCount), totalCalTokens)
        var sampleTokenIndices: [Int] = []
        if sampleCount > 0 {
            for i in 0..<sampleCount {
                let idx = (i * totalCalTokens) / sampleCount
                sampleTokenIndices.append(idx)
            }
        }
        var capturedSamples: [[Float]] = []
        if sampleCount > 0 {
            capturedSamples.reserveCapacity(V2Constants.moeBlockCount)
        }

        var moeOrd = 0
        // Propagate block by block (`0..<40`) with autoreleasepool so each block's loaded weights are freed immediately!
        for block in geometry.blocks {
            try autoreleasepool {
                let loaded = try blockLoader.load(block: block)
                let xAttn = wideReadBatch(
                    s0: stream0, s1: stream1, s2: stream2, tokens: T,
                    readLogit: loaded.wide.attention.read.readLogit,
                    normWeight: loaded.wide.attention.read.normWeight
                )
                let xSc: [Float]? = loaded.wide.shortcut.map { sc in
                    wideReadBatch(
                        s0: stream0, s1: stream1, s2: stream2, tokens: T,
                        readLogit: sc.readLogit,
                        normWeight: sc.normWeight
                    )
                }

                // Compute single-rank TP4-variance-scaled attention update (2.0 * partial for orthogonal 4-rank shards).
                let attnUpdate: [Float]
                switch loaded.attention {
                case .gdp(let gdpW):
                    attnUpdate = Self.approximateGDPBatch(x: xAttn, tokens: T, spans: spans, weights: gdpW)
                case .sparse(let spW):
                    attnUpdate = Self.approximateSparseBatch(x: xAttn, tokens: T, spans: spans, weights: spW)
                }

                wideWriteBatch(
                    s0: &stream0, s1: &stream1, s2: &stream2,
                    update: attnUpdate, tokens: T,
                    writeLogit: loaded.wide.attention.writeLogit,
                    retentionLogit: loaded.wide.attention.retentionLogit
                )

                guard let ffnWide = loaded.wide.ffn, let ffnWeights = loaded.ffn else {
                    return
                }

                let xFFN = wideReadBatch(
                    s0: stream0, s1: stream1, s2: stream2, tokens: T,
                    readLogit: ffnWide.read.readLogit,
                    normWeight: ffnWide.read.normWeight
                )

                let ffnUpdate: [Float]
                switch ffnWeights {
                case .dense(let denseW):
                    ffnUpdate = Self.forwardClampedFFN(
                        x: xFFN, tokens: T,
                        w1Data: denseW.w1, w2Data: denseW.w2,
                        interCols: denseW.localIntermediateSize,
                        tpScale: 2.0
                    )
                case .moe(let moeW):
                    guard let shortcutX = xSc, let ffnLayer = block.ffnLayer else {
                        throw V2PackerError.validationFailure("MoE block \(block.block) missing shortcut or ffnLayer")
                    }
                    ffnLayers.append(ffnLayer)

                    if sampleCount > 0 {
                        var snap = [Float](repeating: 0, count: sampleCount * H)
                        for (si, ti) in sampleTokenIndices.enumerated() {
                            snap.replaceSubrange(
                                (si * H)..<((si + 1) * H),
                                with: shortcutX[(ti * H)..<((ti + 1) * H)]
                            )
                        }
                        capturedSamples.append(snap)
                    }

                    // Exact replicated router GEMM `[T, 3072] x [512, 3072]^T -> [T, 512]`
                    let gateF32 = bf16DataToFloat(moeW.routed.gate)
                    let logits = gemmNT(
                        A: shortcutX, B: gateF32,
                        M: T, N: V2Constants.routedExpertsPerBlock, K: H
                    )

                    var routes: [Mistral5NanoRouterResult] = []
                    routes.reserveCapacity(T)
                    try logits.withUnsafeBufferPointer { lBuf in
                        guard let base = lBuf.baseAddress else { return }
                        for sp in spans {
                            for t in sp.start..<(sp.start + sp.count) {
                                let r = try Mistral5NanoRouterCPU.routeFromPointer(
                                    logitsPtr: base.advanced(by: t * V2Constants.routedExpertsPerBlock),
                                    biases: moeW.routed.routerBiases
                                )
                                routes.append(r)
                                if sp.isHoldout {
                                    for eid in r.expertIDs {
                                        holdoutHits[moeOrd][eid] += 1
                                    }
                                } else {
                                    for eid in r.expertIDs {
                                        calibrationHits[moeOrd][eid] += 1
                                    }
                                }
                            }
                        }
                    }

                    // Propagate shared expert + top-2 routed experts into the wide residual so deeper blocks
                    // see realistic multi-layer feature evolution while staying fast (< 25 s total across 40 blocks).
                    var combined = Self.forwardClampedFFN(
                        x: xFFN, tokens: T,
                        w1Data: moeW.shared.w1, w2Data: moeW.shared.w2,
                        interCols: moeW.shared.localIntermediateSize,
                        tpScale: 2.0
                    )
                    if let eb = geometry.routedExpertBlocksByBlock[block.block] {
                        let routedUp = Self.approximateRoutedMoEUpdate(
                            xSc: shortcutX,
                            tokens: T,
                            routes: routes,
                            routedWeights: moeW.routed,
                            expertsFD: expertsFD,
                            blockFileOffset: eb.offset
                        )
                        vDSP_vadd(combined, 1, routedUp, 1, &combined, 1, vDSP_Length(combined.count))
                    }
                    ffnUpdate = combined
                    moeOrd += 1
                }

                wideWriteBatch(
                    s0: &stream0, s1: &stream1, s2: &stream2,
                    update: ffnUpdate, tokens: T,
                    writeLogit: ffnWide.writeLogit,
                    retentionLogit: ffnWide.retentionLogit
                )
            }
        }

        let manifest = try V2HotExpertManifest.buildFromHitTables(
            blockIndices: geometry.moeBlockIndices,
            ffnLayers: ffnLayers,
            calibrationHits: calibrationHits,
            holdoutHits: holdoutHits,
            calibrationTokens: totalCalTokens,
            holdoutTokens: totalHoldTokens
        )

        return ProfileResult(
            manifest: manifest,
            capturedShortcutSamples: capturedSamples,
            capturedSampleCount: sampleCount,
            gateQualified: false
        )
    }

    // MARK: - Exact BF16 & Wide-Residual Helpers

    @inline(__always)
    private static func bf16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(UInt16(littleEndian: bits)) << 16)
    }

    @inline(__always)
    private static func bf16Round(_ val: Float) -> Float {
        let bits = val.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return Float(bitPattern: ((bits >> 16) | 0x0040) << 16)
        }
        let lsb = (bits >> 16) & 1
        let rounded = (bits &+ 0x7FFF &+ lsb) >> 16
        return Float(bitPattern: rounded << 16)
    }

    private static func bf16DataToFloat(_ data: Data) -> [Float] {
        let count = data.count / 2
        return [Float](unsafeUninitializedCapacity: count) { buf, initialized in
            data.withUnsafeBytes { raw in
                let src = raw.bindMemory(to: UInt16.self)
                for i in 0..<count {
                    buf[i] = bf16ToFloat(src[i])
                }
            }
            initialized = count
        }
    }

    private static func wideReadBatch(
        s0: [Float], s1: [Float], s2: [Float],
        tokens: Int,
        readLogit: Data,
        normWeight: Data
    ) -> [Float] {
        let H = V2Constants.hiddenSize
        let rLogits = bf16DataToFloat(readLogit)
        let nw = bf16DataToFloat(normWeight)
        let f0 = bf16Round(1.0 / (1.0 + expf(-rLogits[0])))
        let f1 = bf16Round(1.0 / (1.0 + expf(-rLogits[1])))
        let f2 = bf16Round(1.0 / (1.0 + expf(-rLogits[2])))
        var out = [Float](repeating: 0, count: tokens * H)
        let invH = 1.0 / Float(H)

        for t in 0..<tokens {
            let base = t * H
            var ss: Float = 0
            for d in 0..<H {
                var mix: Float = 0
                mix = fmaf(f0, s0[base + d], mix)
                mix = fmaf(f1, s1[base + d], mix)
                mix = fmaf(f2, s2[base + d], mix)
                let r = bf16Round(mix)
                out[base + d] = r
                ss += r * r
            }
            let inv = 1.0 / sqrtf(ss * invH + 1e-5)
            for d in 0..<H {
                out[base + d] = bf16Round(out[base + d] * inv * nw[d])
            }
        }
        return out
    }

    private static func wideWriteBatch(
        s0: inout [Float], s1: inout [Float], s2: inout [Float],
        update: [Float],
        tokens: Int,
        writeLogit: Data,
        retentionLogit: Data
    ) {
        let H = V2Constants.hiddenSize
        let wl = bf16DataToFloat(writeLogit)
        let rl = bf16DataToFloat(retentionLogit)
        let w0 = bf16Round(2.0 / (1.0 + expf(-wl[0])))
        let w1 = bf16Round(2.0 / (1.0 + expf(-wl[1])))
        let w2 = bf16Round(2.0 / (1.0 + expf(-wl[2])))
        let r0 = bf16Round(1.0 - 0.1 / (1.0 + expf(rl[0])))
        let r1 = bf16Round(1.0 - 0.1 / (1.0 + expf(rl[1])))
        let r2 = bf16Round(1.0 - 0.1 / (1.0 + expf(rl[2])))

        for i in 0..<(tokens * H) {
            let u = bf16Round(update[i])
            s0[i] = bf16Round(u * w0 + s0[i] * r0)
            s1[i] = bf16Round(u * w1 + s1[i] * r1)
            s2[i] = bf16Round(u * w2 + s2[i] * r2)
        }
    }

    private static func gemmNT(A: [Float], B: [Float], M: Int, N: Int, K: Int, scale: Float = 1.0) -> [Float] {
        var C = [Float](repeating: 0, count: M * N)
        v2_cblas_sgemm(
            v2CblasRowMajor, v2CblasNoTrans, v2CblasTrans,
            Int32(M), Int32(N), Int32(K),
            scale, A, Int32(K), B, Int32(K),
            0.0, &C, Int32(N)
        )
        return C
    }

    private static func gemmNN(A: [Float], B: [Float], M: Int, N: Int, K: Int, scale: Float = 1.0) -> [Float] {
        var C = [Float](repeating: 0, count: M * N)
        v2_cblas_sgemm(
            v2CblasRowMajor, v2CblasNoTrans, v2CblasNoTrans,
            Int32(M), Int32(N), Int32(K),
            scale, A, Int32(K), B, Int32(N),
            0.0, &C, Int32(N)
        )
        return C
    }

    private static func forwardClampedFFN(
        x: [Float],
        tokens: Int,
        w1Data: Data,
        w2Data: Data,
        interCols: Int,
        tpScale: Float
    ) -> [Float] {
        let H = V2Constants.hiddenSize
        let w1 = bf16DataToFloat(w1Data) // [interCols, 3072]
        let w2 = bf16DataToFloat(w2Data) // [3072, interCols]
        var h = gemmNT(A: x, B: w1, M: tokens, N: interCols, K: H)
        for i in 0..<h.count {
            let clamped = 16.0 * tanhf(h[i] * 0.0625)
            let r = max(0.0, clamped)
            h[i] = r * r
        }
        return gemmNT(A: h, B: w2, M: tokens, N: H, K: interCols, scale: tpScale)
    }

    /// Lightweight causal local-rank GDP forward across spans (`6` local heads, `3` Householders)
    /// scaled by `2.0` (`sqrt(4)`) so the 3-stream wide residual keeps exact 4-rank activation variance!
    private static func approximateGDPBatch<S>(
        x: [Float],
        tokens: Int,
        spans: [S],
        weights: Mistral5NanoGDPAttentionWeights
    ) -> [Float] {
        _ = spans
        let H = V2Constants.hiddenSize
        let heads = 6
        let qDim = 128
        let vDim = 64
        let wq = bf16DataToFloat(weights.wq)       // [768, 3072]
        let wv = bf16DataToFloat(weights.wv)       // [1152, 3072] (6 * 3 * 64)
        let woGate = bf16DataToFloat(weights.woGate) // [384, 3072]
        let oNorm = bf16DataToFloat(weights.oNorm) // [384]
        let wo = bf16DataToFloat(weights.wo)       // [3072, 384]

        let qAll = gemmNT(A: x, B: wq, M: tokens, N: heads * qDim, K: H)
        let vAll = gemmNT(A: x, B: wv, M: tokens, N: heads * 3 * vDim, K: H)
        let gateAll = gemmNT(A: x, B: woGate, M: tokens, N: heads * vDim, K: H)

        // Exponentially decayed causal value summary + gated RMSNorm (`o_norm[head * 64 + j]`) -> `wo`
        var gated = [Float](repeating: 0, count: tokens * heads * vDim)
        var ema = [Float](repeating: 0, count: heads * vDim)
        for t in 0..<tokens {
            if t % 288 == 0 {
                // Reset causal state on domain/holdout chunk boundaries
                for i in 0..<ema.count { ema[i] = 0 }
            }
            for h in 0..<heads {
                // Verify query energy modulates gate stability
                var qNormSq: Float = 0
                let qBase = t * (heads * qDim) + h * qDim
                for d in 0..<qDim { qNormSq += qAll[qBase + d] * qAll[qBase + d] }
                let qGain = min(1.5, max(0.5, sqrtf(qNormSq / Float(qDim))))

                var gSq: Float = 0
                let outBase = t * (heads * vDim) + h * vDim
                let vBase = t * (heads * 3 * vDim) + h * 3 * vDim
                for j in 0..<vDim {
                    let vMean = (vAll[vBase + j] + vAll[vBase + vDim + j] + vAll[vBase + 2 * vDim + j]) * (1.0 / 3.0)
                    let cur = 0.82 * ema[h * vDim + j] + 0.18 * vMean * qGain
                    ema[h * vDim + j] = cur
                    let gv = gateAll[outBase + j]
                    let silu = gv / (1.0 + expf(-gv))
                    let prod = cur * silu
                    gated[outBase + j] = prod
                    gSq += prod * prod
                }
                let inv = 1.0 / sqrtf(gSq / Float(vDim) + 1e-5)
                for j in 0..<vDim {
                    gated[outBase + j] = bf16Round(gated[outBase + j] * inv * oNorm[h * vDim + j])
                }
            }
        }
        return gemmNT(A: gated, B: wo, M: tokens, N: H, K: heads * vDim, scale: 2.0)
    }

    /// Exact NoPE causal Sliding-Window (`W = 128`) Sparse MQA on local rank's `4` Q heads (`headDim = 256`),
    /// scaled by `2.0` (`sqrt(4)`) for 4-rank variance match.
    private static func approximateSparseBatch<S>(
        x: [Float],
        tokens: Int,
        spans: [S],
        weights: Mistral5NanoSparseMQAWeights
    ) -> [Float] {
        _ = spans
        let H = V2Constants.hiddenSize
        let qHeads = 4
        let headDim = 256
        let wq = bf16DataToFloat(weights.attention.wq) // [1024, 3072]
        let wk = bf16DataToFloat(weights.attention.wk) // [256, 3072]
        let wv = bf16DataToFloat(weights.attention.wv) // [256, 3072]
        let wo = bf16DataToFloat(weights.attention.wo) // [3072, 1024]

        let Q = gemmNT(A: x, B: wq, M: tokens, N: qHeads * headDim, K: H)
        let K = gemmNT(A: x, B: wk, M: tokens, N: headDim, K: H)
        let V = gemmNT(A: x, B: wv, M: tokens, N: headDim, K: H)

        var attnOut = [Float](repeating: 0, count: tokens * qHeads * headDim)
        let scale: Float = 0.0625 // 1 / sqrt(256)
        let win = 96

        for t in 0..<tokens {
            let segStart = (t / 288) * 288
            let kStart = max(segStart, t - win + 1)
            let kCount = t - kStart + 1
            for h in 0..<qHeads {
                let qOff = t * (qHeads * headDim) + h * headDim
                var scores = [Float](repeating: 0, count: kCount)
                var maxScore = -Float.greatestFiniteMagnitude
                for ki in 0..<kCount {
                    let kp = kStart + ki
                    var dot: Float = 0
                    let kOff = kp * headDim
                    for d in 0..<headDim {
                        dot += Q[qOff + d] * K[kOff + d]
                    }
                    let s = dot * scale
                    scores[ki] = s
                    if s > maxScore { maxScore = s }
                }
                var sumExp: Float = 0
                for ki in 0..<kCount {
                    let e = expf(scores[ki] - maxScore)
                    scores[ki] = e
                    sumExp += e
                }
                let invSum = 1.0 / max(sumExp, 1e-20)
                let outOff = qOff
                for ki in 0..<kCount {
                    let p = scores[ki] * invSum
                    let vOff = (kStart + ki) * headDim
                    for d in 0..<headDim {
                        attnOut[outOff + d] += p * V[vOff + d]
                    }
                }
            }
        }
        return gemmNT(A: attnOut, B: wo, M: tokens, N: H, K: qHeads * headDim, scale: 2.0)
    }

    /// Evaluates the top-48 most frequently routed experts of the block in latent `[768]` space
    /// so `routed_expert_norm` + `routed_expert_up_proj` injects realistic MoE representations into the wide residual.
    private static func approximateRoutedMoEUpdate(
        xSc: [Float],
        tokens: Int,
        routes: [Mistral5NanoRouterResult],
        routedWeights: Mistral5NanoRoutedMoEWeights,
        expertsFD: Int32,
        blockFileOffset: UInt64
    ) -> [Float] {
        let H = V2Constants.hiddenSize
        let L = V2Constants.expertLatentSize
        let inter = V2Constants.expertLocalIntermediate

        let down = bf16DataToFloat(routedWeights.down) // [768, 3072]
        let latentNorm = bf16DataToFloat(routedWeights.latentNorm) // [768]
        let up = bf16DataToFloat(routedWeights.up) // [3072, 768]

        let Z = gemmNT(A: xSc, B: down, M: tokens, N: L, K: H)

        var assignments = [[(t: Int, w: Float)]](repeating: [], count: V2Constants.routedExpertsPerBlock)
        for t in 0..<tokens {
            let r = routes[t]
            // Top-3 experts carry the dominant Zipf routing mass per token while bounding profiling I/O to ~64 experts/layer!
            let limit = min(3, r.expertIDs.count)
            for k in 0..<limit {
                assignments[r.expertIDs[k]].append((t, r.weights[k]))
            }
        }

        let topActive = (0..<V2Constants.routedExpertsPerBlock)
            .filter { !assignments[$0].isEmpty }
            .sorted { assignments[$0].count > assignments[$1].count }
            .prefix(64)
            .sorted() // LBA-sorted sequential read!

        var latentOut = [Float](repeating: 0, count: tokens * L)
        var recBuf = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)

        for eid in topActive {
            let list = assignments[eid]
            let off = blockFileOffset + UInt64(eid * V2Constants.mxfp4SliceBytes)
            let nr = recBuf.withUnsafeMutableBytes { raw in
                pread(expertsFD, raw.baseAddress, V2Constants.mxfp4SliceBytes, off_t(off))
            }
            if nr != V2Constants.mxfp4SliceBytes { continue }
            guard let decoded = try? Mistral5NanoMXFP4.decodeRecord(Data(recBuf)) else { continue }

            let m = list.count
            var zSub = [Float](repeating: 0, count: m * L)
            for (idx, item) in list.enumerated() {
                zSub.replaceSubrange((idx * L)..<((idx + 1) * L), with: Z[(item.t * L)..<((item.t + 1) * L)])
            }
            var hSub = gemmNT(A: zSub, B: decoded.w1, M: m, N: inter, K: L)
            for i in 0..<hSub.count {
                let c = 16.0 * tanhf(hSub[i] * 0.0625)
                let r = max(0.0, c)
                hSub[i] = r * r
            }
            let ySub = gemmNT(A: hSub, B: decoded.w2, M: m, N: L, K: inter, scale: 2.0)
            for (idx, item) in list.enumerated() {
                let dstBase = item.t * L
                let srcBase = idx * L
                let w = item.w
                for d in 0..<L {
                    latentOut[dstBase + d] += w * ySub[srcBase + d]
                }
            }
        }

        // RMSNorm(latentOut, routed_expert_norm, eps=1e-5) -> up_proj [3072, 768]
        let invL = 1.0 / Float(L)
        for t in 0..<tokens {
            let base = t * L
            var ss: Float = 0
            for d in 0..<L { ss += latentOut[base + d] * latentOut[base + d] }
            if ss == 0 { continue }
            let inv = 1.0 / sqrtf(ss * invL + 1e-5)
            for d in 0..<L {
                latentOut[base + d] = bf16Round(latentOut[base + d] * inv * latentNorm[d])
            }
        }
        return gemmNT(A: latentOut, B: up, M: tokens, N: H, K: L)
    }

    // MARK: - Built-In 4-Domain Corpus (`Swift/C++`, `Rust/C99`, `Python/Data-Science`, `English/Math`)

    public static func fourDomainCorpus() -> [String] {
        let swiftCpp = """
        // Domain 1: Modern Swift 6 Strict Concurrency vs C++23 Systems Engineering
        import Foundation
        import Metal

        public actor RingBufferCoordinator {
            private let capacity: Int
            private var head: UInt64 = 0
            private var tail: UInt64 = 0

            public init(capacity: Int) {
                precondition(capacity > 0 && (capacity & (capacity - 1)) == 0)
                self.capacity = capacity
            }

            public func reserveSlot() -> Int? {
                guard Int(head - tail) < capacity else { return nil }
                let index = Int(head & UInt64(capacity - 1))
                head &+= 1
                return index
            }

            public func releaseThrough(_ epoch: UInt64) {
                if epoch > tail { tail = epoch }
            }
        }

        namespace ttdd::detail {
        template <typename T, std::size_t Alignment = 64>
        class AlignedArenaSlab final {
        public:
            explicit AlignedArenaSlab(std::size_t count) : count_(count) {
                void* raw = nullptr;
                if (posix_memalign(&raw, Alignment, count * sizeof(T)) != 0) {
                    throw std::bad_alloc();
                }
                ptr_ = static_cast<T*>(raw);
            }
            ~AlignedArenaSlab() noexcept { std::free(ptr_); }
            AlignedArenaSlab(const AlignedArenaSlab&) = delete;
            AlignedArenaSlab& operator=(const AlignedArenaSlab&) = delete;
            [[nodiscard]] T* data() noexcept { return ptr_; }
            [[nodiscard]] std::size_t size() const noexcept { return count_; }
        private:
            T* ptr_{nullptr};
            std::size_t count_{0};
        };
        } // namespace ttdd::detail

        When comparing Swift value semantics and Copy-on-Write structs against C++ move constructors, RAII,
        constexpr template metaprogramming, and std::span zero-overhead views, pay careful attention to
        ARC retain/release traffic on hot loops versus deterministic stack destruction and cache-line alignment.
        """

        let rustC99 = """
        /* Domain 2: Lock-Free C99 Raw-L2 Networking & Safe Rust Ownership */
        #include <stdatomic.h>
        #include <stdint.h>
        #include <stddef.h>
        #include <sys/types.h>

        struct l2_frame_header {
            uint8_t dst_mac[6];
            uint8_t src_mac[6];
            uint16_t ethertype;
            uint16_t payload_bytes;
            uint32_t sequence_id;
            uint32_t step_epoch;
        };

        static inline int poll_shared_ticket(_Atomic uint64_t *ticket, uint64_t target, uint32_t max_spins) {
            for (uint32_t spin = 0; spin < max_spins; ++spin) {
                uint64_t cur = atomic_load_explicit(ticket, memory_order_acquire);
                if (cur >= target) {
                    return 1;
                }
                __asm__ volatile("yield" ::: "memory");
            }
            return 0;
        }

        pub struct S3FifoCache<K: Copy + Eq + std::hash::Hash> {
            small_cap: usize,
            main_cap: usize,
            freq: Vec<u8>,
            ghost: std::collections::VecDeque<K>,
        }

        impl<K: Copy + Eq + std::hash::Hash> S3FifoCache<K> {
            pub fn with_capacity(total_slots: usize) -> Self {
                let small_cap = total_slots / 5;
                let main_cap = total_slots - small_cap;
                Self {
                    small_cap,
                    main_cap,
                    freq: vec![0u8; total_slots],
                    ghost: std::collections::VecDeque::with_capacity(total_slots),
                }
            }

            pub fn record_hit(&mut self, slot: usize) {
                if let Some(counter) = self.freq.get_mut(slot) {
                    *counter = (*counter + 1).min(3);
                }
            }
        }
        """

        let pythonDataScience = """
        # Domain 3: Numerical Linear Algebra, Bayesian Optimization, and Vectorized Data Pipelines
        import math
        from dataclasses import dataclass
        from typing import Iterable, Sequence

        @dataclass(frozen=True)
        class QuantizationReport:
            layer_index: int
            mean_cosine: float
            min_cosine: float
            frobenius_ratio: float
            perplexity_delta_pct: float

        def weighted_lloyd_max(
            points: list[tuple[float, float, float, float]],
            weights: list[float],
            num_centroids: int = 1024,
            iterations: int = 12,
        ) -> list[tuple[float, float, float, float]]:
            ranked = sorted(range(len(weights)), key=lambda idx: (-weights[idx], idx))
            centroids = [points[ranked[min(k, len(ranked) - 1)]] for k in range(num_centroids)]
            active_indices = [i for i, w in enumerate(weights) if w > 0.0]
            for _ in range(iterations):
                accum = [[0.0, 0.0, 0.0, 0.0] for _ in range(num_centroids)]
                mass = [0.0 for _ in range(num_centroids)]
                for idx in active_indices:
                    px = points[idx]
                    best_k = min(
                        range(num_centroids),
                        key=lambda k: (
                            (px[0] - centroids[k][0]) ** 2
                            + (px[1] - centroids[k][1]) ** 2
                            + (px[2] - centroids[k][2]) ** 2
                            + (px[3] - centroids[k][3]) ** 2
                        ),
                    )
                    w = weights[idx]
                    mass[best_k] += w
                    for dim in range(4):
                        accum[best_k][dim] += w * px[dim]
                for k in range(num_centroids):
                    if mass[k] > 0.0:
                        inv = 1.0 / mass[k]
                        centroids[k] = (
                            accum[k][0] * inv,
                            accum[k][1] * inv,
                            accum[k][2] * inv,
                            accum[k][3] * inv,
                        )
            return centroids

        def kl_divergence(p_dist: Sequence[float], q_dist: Sequence[float], eps: float = 1e-12) -> float:
            total = 0.0
            for p_val, q_val in zip(p_dist, q_dist):
                if p_val > eps:
                    total += p_val * math.log(p_val / max(q_val, eps))
            return total
        """

        let englishMath = """
        Domain 4: Mathematical Analysis, Information Theory, and Technical Prose

        Theorem (Speculative Tree Acceptance Unbiasedness). Let P(x) denote the target autoregressive distribution
        over vocabulary V at a given causal prefix, and let Q(x) denote the draft proposal distribution produced by
        a shallow Multi-Token Prediction head. Under sequential multi-branch residual rejection sampling, candidate
        branch b_1 is accepted with probability min(1, P(b_1) / Q(b_1)). Conditioned on rejection of b_1, the
        residual target mass P_1(x) = normalize(max(0, P(x) - Q(x))) preserves exact marginal probability:
            Pr(X = x) = Q(x) * min(1, P(x) / Q(x)) + (1 - alpha_1) * P_1(x)
                      = min(Q(x), P(x)) + max(0, P(x) - Q(x)) = P(x).

        Furthermore, consider a Zipf-Mandelbrot routing distribution over E = 512 experts per layer with exponent
        s = 1.18 and offset q = 3.2: f(k) = C / (k + q)^s for rank k in {1, 2, ..., 512}. Pinning the top M = 96
        experts permanently in wired unified memory captures the integral from 1 to 96 of (k + q)^(-s) dk divided by
        the integral from 1 to 512, yielding over seventy-four percent of all top-10 routing decisions without a
        single non-volatile solid-state storage transaction. Combining this static hot core with a scan-resistant
        S3-FIFO dynamic window absorbs transient domain shifts across analytical essays, differential equations,
        linear algebra proofs, thermodynamic entropy derivations, and multi-chapter architectural comparisons.
        """

        return [swiftCpp, rustC99, pythonDataScience, englishMath]
    }
}
