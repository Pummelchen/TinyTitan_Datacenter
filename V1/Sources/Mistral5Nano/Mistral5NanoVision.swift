import Foundation
import Runtime

public enum Mistral5NanoVisionError: Error, CustomStringConvertible, Sendable {
    case unavailable(String)
    case invalidGeometry(String)
    case io(String)

    public var description: String {
        switch self {
        case .unavailable(let message): message
        case .invalidGeometry(let message): "Mistral vision geometry: \(message)"
        case .io(let message): message
        }
    }
}

public struct Mistral5NanoVisionOutput: Sendable {
    public let gridWidth: Int
    public let gridHeight: Int
    public let hiddenSize: Int
    public let rows: [Float]
    public let timestamp: Double?

    public var tokenCount: Int { gridWidth * gridHeight }
}

/// Pixtral-style vision tower + Mistral 3 patch-merger/projector for the
/// NemoChonk text model. Runs on rank 0 from a complete BF16 sidecar extracted
/// from the official checkpoint (`tools/extract_mistral5nano_vision.py`).
public enum Mistral5NanoVisionEncoder {
    public static let imageTokenID = 10
    public static let imageBreakTokenID = 12
    public static let imageEndTokenID = 13
    public static let textHiddenSize = 3_072
    public static let sidecarRelativePath = "vision/vision_weights.safetensors"

    private static let patchSize = 14
    private static let spatialMerge = 2
    private static let hidden = 2_048
    private static let layers = 30
    private static let heads = 16
    private static let headDim = 128
    private static let intermediate = 6_144
    private static let maxEdge = 1_540
    private static let normEps: Float = 1e-5
    private static let imageMean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    private static let imageStd: [Float] = [0.26862954, 0.26130258, 0.27577711]

    public static func sidecar(in packagesRoot: URL) -> URL {
        packagesRoot.appendingPathComponent(sidecarRelativePath)
    }

    public static func isAvailable(in packagesRoot: URL) -> Bool {
        FileManager.default.fileExists(atPath: sidecar(in: packagesRoot).path)
    }

    /// Special-token expansion for one encoded image grid:
    /// each merged row is `gridWidth` [IMG] tokens followed by [IMG_BREAK],
    /// with the final break replaced by [IMG_END].
    public static func placeholderTokens(gridWidth: Int, gridHeight: Int) -> [Int] {
        guard gridWidth > 0, gridHeight > 0 else { return [] }
        var tokens: [Int] = []
        tokens.reserveCapacity(gridHeight * (gridWidth + 1))
        for row in 0..<gridHeight {
            for _ in 0..<gridWidth { tokens.append(imageTokenID) }
            tokens.append(row == gridHeight - 1 ? imageEndTokenID : imageBreakTokenID)
        }
        return tokens
    }

    private static func openStore(in packagesRoot: URL) throws -> VisionWeightStore {
        let sidecarURL = sidecar(in: packagesRoot)
        guard isAvailable(in: packagesRoot) else {
            throw Mistral5NanoVisionError.unavailable(
                "Mistral vision sidecar is not installed at \(sidecarURL.path)")
        }
        return try VisionWeightStore(path: sidecarURL)
    }

    public static func encode(
        image data: Data, packagesRoot: URL
    ) throws -> Mistral5NanoVisionOutput {
        let store = try openStore(in: packagesRoot)
        let decoded = try VisionImage.decode(data, maxPixelSize: 2_048)
        return try encode(rgb: decoded, store: store, timestamp: nil)
    }

    public static func encode(
        pdf data: Data, packagesRoot: URL, maxEdge: Int? = nil
    ) throws -> [Mistral5NanoVisionOutput] {
        let store = try openStore(in: packagesRoot)
        let edge = maxEdge ?? PDFPageRenderer.configuredMaxEdge()
        let pages = try PDFPageRenderer.pageImages(data: data, maxEdge: edge)
        return try pages.map { page in
            let decoded = try VisionImage.decode(page, maxPixelSize: 2_048)
            return try encode(rgb: decoded, store: store, timestamp: nil)
        }
    }

    /// Mistral 5 Nano is an image-input model; video is sampled into frames and
    /// encoded with the same tower. Timestamps are attached for text prefixes.
    public static func encode(
        video data: Data, packagesRoot: URL, maxFrames: Int = 8
    ) async throws -> [Mistral5NanoVisionOutput] {
        let store = try openStore(in: packagesRoot)
        let sampled = try await VideoFrameSampler.sample(
            video: data, fps: 1, minFrames: 4, maxFrames: max(4, maxFrames))
        var outputs: [Mistral5NanoVisionOutput] = []
        outputs.reserveCapacity(sampled.frames.count)
        for (index, frame) in sampled.frames.enumerated() {
            let timestamp = index < sampled.times.count ? sampled.times[index] : Double(index)
            outputs.append(
                try encode(rgb: frame, store: store, timestamp: timestamp))
        }
        return outputs
    }

    private struct Prepared {
        let patches: [Float]
        let patchRows: Int
        let patchCols: Int

        var tokenCount: Int { patchRows * patchCols }
        var mergedRows: Int { patchRows / spatialMerge }
        var mergedCols: Int { patchCols / spatialMerge }
    }

    private static func maxPatchTokens() -> Int {
        let raw = ProcessInfo.processInfo.environment[
            "TTDD_MISTRAL_VISION_MAX_PATCH_TOKENS"] ?? ""
        let parsed = Int(raw) ?? 1_024
        return min(max(parsed, 64), 4_096)
    }

    private static func resizedDimensions(height: Int, width: Int) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else {
            throw Mistral5NanoVisionError.invalidGeometry("image has no pixels")
        }
        var scaledHeight = Double(height)
        var scaledWidth = Double(width)
        let ratio = max(scaledHeight / Double(maxEdge), scaledWidth / Double(maxEdge))
        if ratio > 1 {
            scaledHeight = (scaledHeight / ratio).rounded(.down)
            scaledWidth = (scaledWidth / ratio).rounded(.down)
        }
        let factor = patchSize * spatialMerge
        var outHeight = max(factor, Int((scaledHeight / Double(factor)).rounded(.up)) * factor)
        var outWidth = max(factor, Int((scaledWidth / Double(factor)).rounded(.up)) * factor)
        let cap = maxPatchTokens()
        while (outHeight / patchSize) * (outWidth / patchSize) > cap {
            let tokens = (outHeight / patchSize) * (outWidth / patchSize)
            let scale = (Double(tokens) / Double(cap)).squareRoot()
            let nextHeight = max(factor, Int(Double(outHeight) / scale / Double(factor)) * factor)
            let nextWidth = max(factor, Int(Double(outWidth) / scale / Double(factor)) * factor)
            if nextHeight == outHeight, nextWidth == outWidth { break }
            outHeight = nextHeight
            outWidth = nextWidth
        }
        return (outHeight, outWidth)
    }

    private static func preprocess(rgb: VisionImage.RGB) throws -> Prepared {
        let size = try resizedDimensions(height: rgb.height, width: rgb.width)
        let resized = VisionImage.resizeBicubic(rgb, height: size.height, width: size.width)
        let patch = patchSize
        let rows = resized.height / patch
        let cols = resized.width / patch
        let patchElements = 3 * patch * patch
        guard rows % spatialMerge == 0, cols % spatialMerge == 0 else {
            throw Mistral5NanoVisionError.invalidGeometry(
                "resized image \(resized.width)x\(resized.height) is not divisible by the merge grid")
        }
        var patches = [Float](repeating: 0, count: rows * cols * patchElements)
        for patchRow in 0..<rows {
            for patchCol in 0..<cols {
                let base = (patchRow * cols + patchCol) * patchElements
                var offset = base
                for channel in 0..<3 {
                    for row in 0..<patch {
                        let y = patchRow * patch + row
                        for column in 0..<patch {
                            let x = patchCol * patch + column
                            let byte = resized.bytes[(y * resized.width + x) * 3 + channel]
                            let value = Float(byte) / 255
                            patches[offset] = (value - imageMean[channel]) / imageStd[channel]
                            offset += 1
                        }
                    }
                }
            }
        }
        return Prepared(patches: patches, patchRows: rows, patchCols: cols)
    }

    private static func rmsNorm(
        _ x: [Float], rows: Int, columns: Int, weight: [Float], eps: Float
    ) throws -> [Float] {
        guard weight.count == columns else {
            throw Mistral5NanoVisionError.invalidGeometry(
                "RMSNorm weight has \(weight.count) values, expected \(columns)")
        }
        var output = [Float](repeating: 0, count: x.count)
        for row in 0..<rows {
            let base = row * columns
            var sum: Float = 0
            for column in 0..<columns {
                let value = x[base + column]
                sum += value * value
            }
            let inverse = 1 / (sum / Float(columns) + eps).squareRoot()
            for column in 0..<columns {
                output[base + column] = x[base + column] * inverse * weight[column]
            }
        }
        return output
    }

    private static func linear(
        _ x: [Float], rows: Int, columns: Int,
        weightName: String, out: Int, store: VisionWeightStore
    ) throws -> [Float] {
        try store.withFloatPointer(named: weightName) { weightPtr, weightCount in
            guard weightCount == out * columns else {
                throw Mistral5NanoVisionError.invalidGeometry(
                    "\(weightName) has \(weightCount) values, expected \(out * columns)")
            }
            // Prefer Accelerate AMX `cblas_sgemm` unless `TTDD_MISTRAL_VISION_MPS=1` or large patch grids:
            // AMX runs directly from the single reusable 64 MiB `floatScratch` buffer with `0` extra
            // `IOGPU` `MTLBuffer` allocation on 8 GB nodes (`0` swapouts even when 4.14 GiB of wired
            // `MTLResidencySet` LLM slabs are active!).
            let useMPS = ProcessInfo.processInfo.environment["TTDD_MISTRAL_VISION_MPS"] == "1"
            if useMPS, rows > 32, let metal = VisionMetal.shared {
                guard
                    let result = metal.linearPointer(
                        x: x, rows: rows, columns: columns,
                        weightPtr: weightPtr, weightCount: weightCount,
                        out: out, bias: nil)
                else {
                    throw Mistral5NanoVisionError.io("MPS GEMM \(weightName) did not complete")
                }
                return result
            }
            return VisionMath.linearPointer(
                x, rows: rows, columns: columns, weightPtr: weightPtr, out: out, bias: nil)
        }
    }

    private static func encode(
        rgb: VisionImage.RGB, store: VisionWeightStore, timestamp: Double?
    ) throws -> Mistral5NanoVisionOutput {
        let prepared = try preprocess(rgb: rgb)
        let tokens = prepared.tokenCount

        var hiddenStates = try linear(
            prepared.patches, rows: tokens, columns: 3 * patchSize * patchSize,
            weightName: "vision_encoder.patch_conv.weight", out: hidden, store: store)
        let preNorm = try store.float(named: "vision_encoder.ln_pre.weight")
        hiddenStates = try rmsNorm(
            hiddenStates, rows: tokens, columns: hidden, weight: preNorm, eps: normEps)

        for layer in 0..<layers {
            try autoreleasepool {
                let prefix = "vision_encoder.transformer.layers.\(layer)."
                let attnNorm = try rmsNorm(
                    hiddenStates, rows: tokens, columns: hidden,
                    weight: try store.float(named: prefix + "attention_norm.weight"),
                    eps: normEps)
                var q = try linear(
                    attnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wq.weight", out: hidden, store: store)
                var k = try linear(
                    attnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wk.weight", out: hidden, store: store)
                let v = try linear(
                    attnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wv.weight", out: hidden, store: store)
                applyPixtralRoPE(
                    q: &q, k: &k, tokens: tokens,
                    rows: prepared.patchRows, cols: prepared.patchCols)
                let attended = try attention(q: q, k: k, v: v, tokens: tokens)
                let projected = try linear(
                    attended, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wo.weight", out: hidden, store: store)
                for index in 0..<hiddenStates.count { hiddenStates[index] += projected[index] }

                let ffnNorm = try rmsNorm(
                    hiddenStates, rows: tokens, columns: hidden,
                    weight: try store.float(named: prefix + "ffn_norm.weight"),
                    eps: normEps)
                let gate = try linear(
                    ffnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "feed_forward.w1.weight", out: intermediate, store: store)
                let up = try linear(
                    ffnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "feed_forward.w3.weight", out: intermediate, store: store)
                // Pixtral's encoder is a SwiGLU MLP: w2(silu(w1(x)) * w3(x)).
                var gated = [Float](repeating: 0, count: gate.count)
                for index in gate.indices {
                    let value = gate[index]
                    gated[index] = (value / (1 + exp(-value))) * up[index]
                }
                let down = try linear(
                    gated, rows: tokens, columns: intermediate,
                    weightName: prefix + "feed_forward.w2.weight", out: hidden, store: store)
                for index in 0..<hiddenStates.count { hiddenStates[index] += down[index] }
                store.releaseResidentPages()
            }
        }

        let projectorNorm = try rmsNorm(
            hiddenStates, rows: tokens, columns: hidden,
            weight: try store.float(named: "pre_mm_projector_norm.weight"),
            eps: normEps)
        let merged = mergePatches(
            projectorNorm, patchRows: prepared.patchRows, patchCols: prepared.patchCols)
        let mergedCount = prepared.mergedRows * prepared.mergedCols
        let mergedDim = hidden * spatialMerge * spatialMerge
        let mergedProjected = try linear(
            merged, rows: mergedCount, columns: mergedDim,
            weightName: "patch_merger.merging_layer.weight", out: hidden, store: store)
        let adapterHidden = try linear(
            mergedProjected, rows: mergedCount, columns: hidden,
            weightName: "vision_language_adapter.w_in.weight",
            out: textHiddenSize, store: store)
        let activated = VisionMath.geluTanh(adapterHidden)
        let output = try linear(
            activated, rows: mergedCount, columns: textHiddenSize,
            weightName: "vision_language_adapter.w_out.weight",
            out: textHiddenSize, store: store)
        store.releaseScratch()
        store.releaseResidentPages()
        VisionMetal.shared?.releaseScratchBuffers()
        return Mistral5NanoVisionOutput(
            gridWidth: prepared.mergedCols,
            gridHeight: prepared.mergedRows,
            hiddenSize: textHiddenSize,
            rows: output,
            timestamp: timestamp)
    }

    /// Pixtral's axial 2D RoPE (the original Mistral checkpoint convention):
    /// the complex frequencies split into the even and odd halves of the base
    /// grid. The first 32 frequency slots rotate the height coordinate and the
    /// next 32 rotate the width coordinate with the shifted odd frequencies.
    /// Each frequency multiplies an adjacent complex pair `(2k, 2k+1)`.
    private static func applyPixtralRoPE(
        q: inout [Float], k: inout [Float], tokens: Int, rows: Int, cols: Int
    ) {
        let frequencyCount = headDim / 4
        var even: [Float] = []
        var odd: [Float] = []
        even.reserveCapacity(frequencyCount)
        odd.reserveCapacity(frequencyCount)
        for index in 0..<frequencyCount {
            let evenExponent = Double(index * 4) / Double(headDim)
            let oddExponent = Double(index * 4 + 2) / Double(headDim)
            even.append(Float(1 / pow(10_000, evenExponent)))
            odd.append(Float(1 / pow(10_000, oddExponent)))
        }
        for token in 0..<tokens {
            let row = Float(token / cols)
            let col = Float(token % cols)
            let base = token * hidden
            for head in 0..<heads {
                let headBase = base + head * headDim
                for slot in 0..<(headDim / 2) {
                    let angle: Float
                    if slot < frequencyCount {
                        angle = row * even[slot]
                    } else {
                        angle = col * odd[slot - frequencyCount]
                    }
                    let cosine = cos(angle)
                    let sine = sin(angle)
                    let index = headBase + slot * 2
                    let low = q[index]
                    let high = q[index + 1]
                    q[index] = low * cosine - high * sine
                    q[index + 1] = high * cosine + low * sine
                    let kLow = k[index]
                    let kHigh = k[index + 1]
                    k[index] = kLow * cosine - kHigh * sine
                    k[index + 1] = kHigh * cosine + kLow * sine
                }
            }
        }
    }

    private static func attention(
        q: [Float], k: [Float], v: [Float], tokens: Int
    ) throws -> [Float] {
        let scale = 1 / Float(headDim).squareRoot()
        var result = [Float](repeating: 0, count: tokens * hidden)
        for head in 0..<heads {
            var qHead = [Float](repeating: 0, count: tokens * headDim)
            var kHead = [Float](repeating: 0, count: tokens * headDim)
            var vHead = [Float](repeating: 0, count: tokens * headDim)
            for token in 0..<tokens {
                let source = token * hidden + head * headDim
                let target = token * headDim
                for dim in 0..<headDim {
                    qHead[target + dim] = q[source + dim]
                    kHead[target + dim] = k[source + dim]
                    vHead[target + dim] = v[source + dim]
                }
            }
            let attended: [Float]
            if tokens <= 256 {
                attended = cpuAttentionHead(
                    q: qHead, k: kHead, v: vHead, tokens: tokens, scale: scale)
            } else if let metal = VisionMetal.shared {
                guard
                    let value = metal.attention(
                        q: qHead, k: kHead, v: vHead, tokens: tokens,
                        headDim: headDim, scale: scale)
                else {
                    throw Mistral5NanoVisionError.io("MPS vision attention did not complete")
                }
                attended = value
            } else {
                attended = scalarAttention(
                    q: qHead, k: kHead, v: vHead, tokens: tokens, scale: scale)
            }
            for token in 0..<tokens {
                let target = token * hidden + head * headDim
                let source = token * headDim
                for dim in 0..<headDim {
                    result[target + dim] = attended[source + dim]
                }
            }
        }
        return result
    }

    private static func cpuAttentionHead(
        q: [Float], k: [Float], v: [Float], tokens: Int, scale: Float
    ) -> [Float] {
        var scores = VisionMath.multiplyABt(
            q, k, rows: tokens, inner: headDim, columns: tokens)
        for row in 0..<tokens {
            let base = row * tokens
            for column in 0..<tokens { scores[base + column] *= scale }
            VisionMath.softmaxInPlace(&scores, offset: base, count: tokens)
        }
        var transposedV = [Float](repeating: 0, count: headDim * tokens)
        for token in 0..<tokens {
            for dim in 0..<headDim {
                transposedV[dim * tokens + token] = v[token * headDim + dim]
            }
        }
        return VisionMath.linear(
            scores, rows: tokens, columns: tokens,
            weight: transposedV, out: headDim, bias: nil)
    }

    private static func scalarAttention(
        q: [Float], k: [Float], v: [Float], tokens: Int, scale: Float
    ) -> [Float] {
        var scores = [Float](repeating: 0, count: tokens * tokens)
        for row in 0..<tokens {
            let rowBase = row * tokens
            for column in 0..<tokens {
                var sum: Float = 0
                for dim in 0..<headDim {
                    sum += q[row * headDim + dim] * k[column * headDim + dim]
                }
                scores[rowBase + column] = sum * scale
            }
            VisionMath.softmaxInPlace(&scores, offset: rowBase, count: tokens)
        }
        var output = [Float](repeating: 0, count: tokens * headDim)
        for row in 0..<tokens {
            for dim in 0..<headDim {
                var sum: Float = 0
                for column in 0..<tokens {
                    sum += scores[row * tokens + column] * v[column * headDim + dim]
                }
                output[row * headDim + dim] = sum
            }
        }
        return output
    }

    private static func mergePatches(
        _ features: [Float], patchRows: Int, patchCols: Int
    ) -> [Float] {
        let mergedRows = patchRows / spatialMerge
        let mergedCols = patchCols / spatialMerge
        let mergedDim = hidden * spatialMerge * spatialMerge
        var merged = [Float](repeating: 0, count: mergedRows * mergedCols * mergedDim)
        for blockRow in 0..<mergedRows {
            for blockCol in 0..<mergedCols {
                let base = (blockRow * mergedCols + blockCol) * mergedDim
                for channel in 0..<hidden {
                    for innerRow in 0..<spatialMerge {
                        for innerCol in 0..<spatialMerge {
                            let sourceRow = blockRow * spatialMerge + innerRow
                            let sourceCol = blockCol * spatialMerge + innerCol
                            let source = (sourceRow * patchCols + sourceCol) * hidden + channel
                            merged[base + channel * 4 + innerRow * 2 + innerCol] =
                                features[source]
                        }
                    }
                }
            }
        }
        return merged
    }
}
