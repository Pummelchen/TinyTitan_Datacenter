import Foundation

/// A configurable vision transformer: patch embedding, interpolated learned
/// position embedding, axial-2D-RoPE attention, MLP blocks and the 2×2 merger.
///
/// Dense GEMMs, attention and softmax run on the GPU through
/// MetalPerformanceShaders. Layer normalisation, GELU, RoPE and the position
/// sampler stay on the CPU, exactly as in the sister project's verified path.
/// Production construction fails closed when Metal is unavailable; the CPU
/// path exists only as the oracle used by parity tests (`forceCPU: true`).
///
/// Weights are converted from the BF16 sidecar one block at a time, so a
/// forward pass never holds more than one block's float copy (~60 MB) even
/// though the full tower is ~1.8 GB in float32.
package final class VisionTower {
    /// Upper bound on patch tokens processed by one forward pass. Attention
    /// scores are `tokens × tokens` floats per head, so an unbounded input can
    /// allocate gigabytes and take the node down.
    package static let maximumTokens = 4_096

    private struct Profile {
        var patchNanoseconds: UInt64 = 0
        var positionNanoseconds: UInt64 = 0
        var normNanoseconds: UInt64 = 0
        var qkvNanoseconds: UInt64 = 0
        var attentionNanoseconds: UInt64 = 0
        var projNanoseconds: UInt64 = 0
        var fc1Nanoseconds: UInt64 = 0
        var geluNanoseconds: UInt64 = 0
        var fc2Nanoseconds: UInt64 = 0
        var releaseNanoseconds: UInt64 = 0
        var mergerNanoseconds: UInt64 = 0
        var aneMLPNanoseconds: UInt64 = 0
    }

    private struct BlockNames {
        let norm1Weight: String
        let norm1Bias: String
        let norm2Weight: String
        let norm2Bias: String
        let qkvWeight: String
        let qkvBias: String
        let projWeight: String
        let projBias: String
        let fc1Weight: String
        let fc1Bias: String
        let fc2Weight: String
        let fc2Bias: String
    }

    package let config: VisionTowerConfig
    private let store: VisionWeightStore
    private let metal: VisionMetal?
    private let blockNames: [BlockNames]
    private let profileEnabled =
        ProcessInfo.processInfo.environment["TTDD_VISION_PROFILE"] == "1"
    private let aneMLP: VisionANEMLP?
    private let aneLayerLimit: Int
    /// Set when a default (non-explicit) ANE MLP call faults; the remaining
    /// blocks of this tower then use the Metal MLP.
    private var aneFaulted = false
    /// Number of blocks that fell back from the ANE MLP to Metal.
    package private(set) var aneFallbackBlocks = 0

    /// `forceCPU` is the test-only oracle path. Production callers use the
    /// default and fail closed without a Metal device.
    package init(
        config: VisionTowerConfig, store: VisionWeightStore,
        forceCPU: Bool = false, forceMetalMLP: Bool = false
    ) throws {
        self.config = config
        self.store = store
        self.metal = forceCPU ? nil : VisionMetal.shared
        if !forceCPU && self.metal == nil {
            throw VisionTowerError.io(
                "no Metal device; media encoding requires the GPU")
        }
        self.aneMLP =
            forceCPU || forceMetalMLP
            ? nil : try VisionANEMLP.fromConfiguration(
                sidecarPath: store.path, hidden: config.hiddenSize,
                layerCount: config.depth, sidecarHeaderSHA256: store.headerSHA256)
        let rawLimit = ProcessInfo.processInfo.environment["TTDD_VISION_ANE_LAYER_LIMIT"]
        self.aneLayerLimit = min(
            config.depth, max(0, rawLimit.flatMap(Int.init) ?? config.depth))
        self.blockNames = (0..<config.depth).map { layer in
            let prefix = "blocks.\(layer)."
            return BlockNames(
                norm1Weight: prefix + "norm1.weight",
                norm1Bias: prefix + "norm1.bias",
                norm2Weight: prefix + "norm2.weight",
                norm2Bias: prefix + "norm2.bias",
                qkvWeight: prefix + "attn.qkv.weight",
                qkvBias: prefix + "attn.qkv.bias",
                projWeight: prefix + "attn.proj.weight",
                projBias: prefix + "attn.proj.bias",
                fc1Weight: prefix + "mlp.linear_fc1.weight",
                fc1Bias: prefix + "mlp.linear_fc1.bias",
                fc2Weight: prefix + "mlp.linear_fc2.weight",
                fc2Bias: prefix + "mlp.linear_fc2.bias")
        }
        try validateSidecar()
    }

    /// The backend a qualification report should print.
    package var backend: String { metal == nil ? "cpu" : "metal" }

    /// Fail closed on a missing or mis-shaped tensor before any media work
    /// starts, so a wrong sidecar cannot produce plausible-looking rows.
    private func validateSidecar() throws {
        let hidden = config.hiddenSize
        let merged = config.mergedHidden
        let expected: [(String, [Int])] = [
            ("patch_embed.proj.weight", [hidden, config.inChannels, config.temporalPatchSize, config.patchSize, config.patchSize]),
            ("patch_embed.proj.bias", [hidden]),
            ("pos_embed.weight", [config.positionGridSide * config.positionGridSide, hidden]),
            ("merger.norm.weight", [hidden]),
            ("merger.norm.bias", [hidden]),
            ("merger.linear_fc1.weight", [merged, merged]),
            ("merger.linear_fc1.bias", [merged]),
            ("merger.linear_fc2.weight", [config.outHiddenSize, merged]),
            ("merger.linear_fc2.bias", [config.outHiddenSize])
        ]
        for (name, shape) in expected {
            try requireShape(name, shape)
        }
        for names in blockNames {
            try requireShape(names.norm1Weight, [hidden])
            try requireShape(names.norm1Bias, [hidden])
            try requireShape(names.norm2Weight, [hidden])
            try requireShape(names.norm2Bias, [hidden])
            try requireShape(names.qkvWeight, [hidden * 3, hidden])
            try requireShape(names.qkvBias, [hidden * 3])
            try requireShape(names.projWeight, [hidden, hidden])
            try requireShape(names.projBias, [hidden])
            try requireShape(names.fc1Weight, [config.intermediateSize, hidden])
            try requireShape(names.fc1Bias, [config.intermediateSize])
            try requireShape(names.fc2Weight, [hidden, config.intermediateSize])
            try requireShape(names.fc2Bias, [hidden])
        }
    }

    private func requireShape(_ name: String, _ shape: [Int]) throws {
        guard let actual = store.shape(of: name) else {
            throw VisionTowerError.missingTensor(name)
        }
        guard actual == shape else {
            throw VisionTowerError.badGeometry(
                "\(name) is \(actual), the tower expects \(shape)")
        }
    }

    private func linear(
        _ x: [Float], rows: Int, columns: Int,
        weight name: String, bias biasName: String, out: Int
    ) throws -> [Float] {
        let weight = try store.float(named: name)
        let bias = try store.float(named: biasName)
        if let metal {
            guard
                let result = metal.linear(
                    x: x, rows: rows, columns: columns,
                    weight: weight, out: out, bias: bias)
            else {
                throw VisionTowerError.io("MPS GEMM \(name) did not complete")
            }
            return result
        }
        return VisionMath.linear(
            x, rows: rows, columns: columns, weight: weight, out: out, bias: bias)
    }

    /// `patches` is [tokens, patchElements] row-major; `positionIndices` and
    /// `positionWeights` are [tokens, mergeUnit] bilinear samples into the
    /// learned position grid; `positionIDs` is [tokens, 2] (h, w).
    package func forward(
        patches: [Float], tokens: Int,
        positionIndices: [Int32], positionWeights: [Float],
        positionIDs: [Int32], segmentLengths: [Int]? = nil
    ) throws -> [Float] {
        guard tokens > 0, tokens <= Self.maximumTokens else {
            throw VisionTowerError.badGeometry(
                "vision token count \(tokens) exceeds the limit of \(Self.maximumTokens)")
        }
        guard patches.count == tokens * config.patchElements,
            positionIndices.count == tokens * config.mergeUnit,
            positionWeights.count == tokens * config.mergeUnit,
            positionIDs.count == tokens * 2,
            tokens % config.mergeUnit == 0
        else {
            throw VisionTowerError.badGeometry("input shapes do not match the tower")
        }
        if let segmentLengths {
            guard segmentLengths.allSatisfy({ $0 > 0 }),
                segmentLengths.reduce(0, +) == tokens
            else {
                throw VisionTowerError.badGeometry(
                    "attention segments do not cover the token sequence")
            }
        }
        let forwardStart = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        var profile = Profile()
        var tick = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        var hidden = try linear(
            patches, rows: tokens, columns: config.patchElements,
            weight: "patch_embed.proj.weight",
            bias: "patch_embed.proj.bias",
            out: config.hiddenSize)
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.patchNanoseconds = now &- tick
            tick = now
        }
        let position = try positionEmbedding(
            tokens: tokens, indices: positionIndices, weights: positionWeights)
        for index in 0..<hidden.count {
            hidden[index] += position[index]
        }
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.positionNanoseconds = now &- tick
            tick = now
        }

        for (layer, names) in blockNames.enumerated() {
            hidden = try forwardBlock(
                hidden, layer: layer, names: names, tokens: tokens,
                positionIDs: positionIDs, segmentLengths: segmentLengths,
                profile: &profile, tick: &tick)
            if profileEnabled { tick = DispatchTime.now().uptimeNanoseconds }
            store.releaseResidentPages()
            if profileEnabled {
                let now = DispatchTime.now().uptimeNanoseconds
                profile.releaseNanoseconds &+= now &- tick
                tick = now
            }
        }

        let mergerStart = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        let normalized = VisionMath.layerNorm(
            hidden, rows: tokens, columns: config.hiddenSize,
            weight: try store.float(named: "merger.norm.weight"),
            bias: try store.float(named: "merger.norm.bias"),
            eps: config.layerNormEps)
        var merged = [Float](repeating: 0, count: (tokens / config.mergeUnit) * config.mergedHidden)
        for row in 0..<(tokens / config.mergeUnit) {
            let source = row * config.mergedHidden
            for index in 0..<config.mergedHidden {
                merged[source + index] = normalized[source + index]
            }
        }
        let mergedFC1 = try linear(
            merged, rows: tokens / config.mergeUnit, columns: config.mergedHidden,
            weight: "merger.linear_fc1.weight",
            bias: "merger.linear_fc1.bias",
            out: config.mergedHidden)
        let mergedActivated = VisionMath.geluTanh(mergedFC1)
        let output = try linear(
            mergedActivated, rows: tokens / config.mergeUnit,
            columns: config.mergedHidden,
            weight: "merger.linear_fc2.weight",
            bias: "merger.linear_fc2.bias",
            out: config.outHiddenSize)
        store.releaseResidentPages()
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.mergerNanoseconds = now &- mergerStart
            let total = now &- forwardStart
            func ms(_ ns: UInt64) -> String {
                String(format: "%.1f", Double(ns) / 1_000_000.0)
            }
            print(
                "[VISION-PROFILE tokens=\(tokens) patch=\(ms(profile.patchNanoseconds))"
                    + " pos=\(ms(profile.positionNanoseconds)) norm=\(ms(profile.normNanoseconds))"
                    + " qkv=\(ms(profile.qkvNanoseconds)) attention=\(ms(profile.attentionNanoseconds))"
                    + " proj=\(ms(profile.projNanoseconds)) fc1=\(ms(profile.fc1Nanoseconds))"
                    + " gelu=\(ms(profile.geluNanoseconds)) fc2=\(ms(profile.fc2Nanoseconds))"
                    + " release=\(ms(profile.releaseNanoseconds)) merger=\(ms(profile.mergerNanoseconds))"
                    + " aneMLP=\(ms(profile.aneMLPNanoseconds)) total=\(ms(total))]")
            fflush(stdout)
        }
        return output
    }

    /// One block. The weight arrays and their GPU buffers live only for this
    /// call, then the mapped pages are dropped before the next block is read.
    private func forwardBlock(
        _ input: [Float], layer: Int, names: BlockNames, tokens: Int,
        positionIDs: [Int32], segmentLengths: [Int]?,
        profile: inout Profile, tick: inout UInt64
    ) throws -> [Float] {
        var hidden = input
        let normed = VisionMath.layerNorm(
            hidden, rows: tokens, columns: config.hiddenSize,
            weight: try store.float(named: names.norm1Weight),
            bias: try store.float(named: names.norm1Bias),
            eps: config.layerNormEps)
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.normNanoseconds &+= now &- tick
            tick = now
        }
        let qkv = try linear(
            normed, rows: tokens, columns: config.hiddenSize,
            weight: names.qkvWeight, bias: names.qkvBias,
            out: config.hiddenSize * 3)
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.qkvNanoseconds &+= now &- tick
            tick = now
        }
        let attention = try attention(
            qkv, tokens: tokens, positionIDs: positionIDs,
            segmentLengths: segmentLengths)
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.attentionNanoseconds &+= now &- tick
            tick = now
        }
        let projected = try linear(
            attention, rows: tokens, columns: config.hiddenSize,
            weight: names.projWeight, bias: names.projBias,
            out: config.hiddenSize)
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.projNanoseconds &+= now &- tick
            tick = now
        }
        for index in 0..<hidden.count { hidden[index] += projected[index] }

        let normed2 = VisionMath.layerNorm(
            hidden, rows: tokens, columns: config.hiddenSize,
            weight: try store.float(named: names.norm2Weight),
            bias: try store.float(named: names.norm2Bias),
            eps: config.layerNormEps)
        if profileEnabled {
            let now = DispatchTime.now().uptimeNanoseconds
            profile.normNanoseconds &+= now &- tick
            tick = now
        }
        let contracted: [Float]
        var aneRows: [Float]?
        if let aneMLP, layer < aneLayerLimit, !aneFaulted {
            let start = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
            do {
                aneRows = try aneMLP.forward(normed2, tokens: tokens, layer: layer)
            } catch {
                // An explicit ANE request must fail; the default backend keeps
                // the media request alive on the Metal MLP instead.
                if aneMLP.explicit { throw error }
                aneFaulted = true
                print("[VISION-ANE] \(error); falling back to Metal MLP from layer \(layer)")
                fflush(stdout)
            }
            if profileEnabled {
                let now = DispatchTime.now().uptimeNanoseconds
                profile.aneMLPNanoseconds &+= now &- start
                tick = now
            }
        }
        if aneMLP != nil, layer < aneLayerLimit, aneRows == nil {
            aneFallbackBlocks += 1
        }
        if let aneRows {
            contracted = aneRows
        } else {
            let expanded = try linear(
                normed2, rows: tokens, columns: config.hiddenSize,
                weight: names.fc1Weight, bias: names.fc1Bias,
                out: config.intermediateSize)
            if profileEnabled {
                let now = DispatchTime.now().uptimeNanoseconds
                profile.fc1Nanoseconds &+= now &- tick
                tick = now
            }
            let activated = VisionMath.geluTanh(expanded)
            if profileEnabled {
                let now = DispatchTime.now().uptimeNanoseconds
                profile.geluNanoseconds &+= now &- tick
                tick = now
            }
            contracted = try linear(
                activated, rows: tokens, columns: config.intermediateSize,
                weight: names.fc2Weight, bias: names.fc2Bias,
                out: config.hiddenSize)
            if profileEnabled {
                let now = DispatchTime.now().uptimeNanoseconds
                profile.fc2Nanoseconds &+= now &- tick
                tick = now
            }
        }
        for index in 0..<hidden.count { hidden[index] += contracted[index] }
        return hidden
    }

    private func positionEmbedding(
        tokens: Int, indices: [Int32], weights: [Float]
    ) throws -> [Float] {
        let positionWeight = try store.float(named: "pos_embed.weight")
        var result = [Float](repeating: 0, count: tokens * config.hiddenSize)
        for token in 0..<tokens {
            for corner in 0..<config.mergeUnit {
                let row = Int(indices[token * config.mergeUnit + corner])
                let weight = weights[token * config.mergeUnit + corner]
                let source = row * config.hiddenSize
                let target = token * config.hiddenSize
                for index in 0..<config.hiddenSize {
                    result[target + index] += positionWeight[source + index] * weight
                }
            }
        }
        return result
    }

    private func attention(
        _ qkv: [Float], tokens: Int, positionIDs: [Int32],
        segmentLengths: [Int]?
    ) throws -> [Float] {
        let hidden = config.hiddenSize
        let headDim = config.headDim
        let scale = 1 / Float(headDim).squareRoot()
        var result = [Float](repeating: 0, count: tokens * hidden)
        for head in 0..<config.numHeads {
            var q = [Float](repeating: 0, count: tokens * headDim)
            var k = [Float](repeating: 0, count: tokens * headDim)
            var v = [Float](repeating: 0, count: tokens * headDim)
            for token in 0..<tokens {
                let base = token * hidden * 3 + head * headDim
                let target = token * headDim
                for dim in 0..<headDim {
                    q[target + dim] = qkv[base + dim]
                    k[target + dim] = qkv[base + hidden + dim]
                    v[target + dim] = qkv[base + hidden * 2 + dim]
                }
            }
            VisionMath.applyAxialRoPE(
                q: &q, k: &k, tokens: tokens, headDim: headDim,
                positionIDs: positionIDs, theta: config.ropeTheta)
            var start = 0
            for length in segmentLengths ?? [tokens] {
                let end = start + length
                if let metal {
                    let segment = start * headDim
                    let count = length * headDim
                    let qs = Array(q[segment..<(segment + count)])
                    let ks = Array(k[segment..<(segment + count)])
                    let vs = Array(v[segment..<(segment + count)])
                    guard
                        let attended = metal.attention(
                            q: qs, k: ks, v: vs, tokens: length,
                            headDim: headDim, scale: scale)
                    else {
                        throw VisionTowerError.io("MPS attention did not complete")
                    }
                    for row in 0..<length {
                        let target = (start + row) * hidden + head * headDim
                        let source = row * headDim
                        for dim in 0..<headDim {
                            result[target + dim] = attended[source + dim]
                        }
                    }
                } else {
                    let scalar = scalarAttention(
                        q: q, k: k, v: v, start: start, length: length,
                        headDim: headDim, scale: scale)
                    for row in 0..<length {
                        let target = (start + row) * hidden + head * headDim
                        for dim in 0..<headDim {
                            result[target + dim] = scalar[row * headDim + dim]
                        }
                    }
                }
                start = end
            }
        }
        return result
    }

    private func scalarAttention(
        q: [Float], k: [Float], v: [Float], start: Int, length: Int,
        headDim: Int, scale: Float
    ) -> [Float] {
        var scores = [Float](repeating: 0, count: length * length)
        for row in 0..<length {
            let rowBase = row * length
            let globalRow = start + row
            for column in 0..<length {
                let globalColumn = start + column
                var sum: Float = 0
                for dim in 0..<headDim {
                    sum += q[globalRow * headDim + dim] * k[globalColumn * headDim + dim]
                }
                scores[rowBase + column] = sum * scale
            }
            VisionMath.softmaxInPlace(&scores, offset: rowBase, count: length)
        }
        var output = [Float](repeating: 0, count: length * headDim)
        for row in 0..<length {
            for dim in 0..<headDim {
                var sum: Float = 0
                for column in 0..<length {
                    sum +=
                        scores[row * length + column]
                        * v[(start + column) * headDim + dim]
                }
                output[row * headDim + dim] = sum
            }
        }
        return output
    }
}
