import Foundation
import Metal
import Core
import Package
import MetalBackend
import Transport

public protocol DistributedPLEAllGathering {
    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16]
}

extension BidirectionalRingTransport: DistributedPLEAllGathering {
    public func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        var output = [Float16](repeating: 0, count: local.count * 4)
        try local.withUnsafeBytes { source in
            try output.withUnsafeMutableBytes { destination in
                try allGather(
                    local: source.baseAddress!, output: destination.baseAddress!,
                    chunkBytes: source.count, layer: 1
                )
            }
        }
        return output
    }
}

struct DistributedBackendCheckpoint {
    let layer: Int
    let kind: Qwen38Geometry.LayerKind?
    let position: Int
    let currentPosition: Int
    let first: [UInt8]?
    let second: [UInt8]?
    let qsaRows: [[UInt8]]
    let rawIndexKey: [UInt8]?
    let pleHistory: [UInt8]?
}

final class DistributedBackendAdditionalState {
    var gdnPositions: [Int]
    var qsaPositions: [Int]
    let qsaKScales: [MTLBuffer]
    let qsaKBiases: [MTLBuffer]
    let qsaVScales: [MTLBuffer]
    let qsaVBiases: [MTLBuffer]
    let qsaRawIndexKeys: [MTLBuffer]
    let pleState: PLEConvolutionState
    private let maxSeqLen: Int
    private let qsaKVHeads: Int
    private let qsaHeadDim: Int
    private let indexerHeadDim: Int

    init(context: MetalContext, configuration: DistributedBackendConfiguration) throws {
        gdnPositions = [Int](repeating: 0, count: 48)
        qsaPositions = [Int](repeating: 0, count: 48)
        maxSeqLen = configuration.maxSeqLen
        qsaKVHeads = configuration.qsaLocalKVHeads
        qsaHeadDim = configuration.qsaHeadDim
        indexerHeadDim = configuration.indexerHeadDim
        let groups = (configuration.qsaHeadDim + 63) / 64
        let affineBytes = configuration.maxSeqLen * configuration.qsaLocalKVHeads * groups * 2
        qsaKScales = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaKBiases = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaVScales = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaVBiases = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaRawIndexKeys = try (0..<12).map { _ in
            try context.makeSharedBuffer(byteCount: configuration.maxSeqLen * configuration.indexerHeadDim * 2)
        }
        pleState = try PLEConvolutionState(
            context: context, channels: configuration.hcStreams * configuration.hiddenDim
        )
    }

    func checkpoint(
        layer: Int, kind: Qwen38Geometry.LayerKind, state: SessionState
    ) -> DistributedBackendCheckpoint {
        let position = kind == .gdn ? gdnPositions[layer] : qsaPositions[layer]
        var first: [UInt8]?
        var second: [UInt8]?
        var rows: [[UInt8]] = []
        var raw: [UInt8]?
        if kind == .gdn {
            let index = Self.gdnIndex(layer)
            first = bytes(state.gdnRecurrentStates[index])
            second = bytes(state.gdnConvStates[index])
        } else {
            let index = Self.qsaIndex(layer)
            let cacheBuffers = [
                state.qsaKCache[index], state.qsaVCache[index],
                qsaKScales[index], qsaKBiases[index], qsaVScales[index], qsaVBiases[index],
            ]
            rows = cacheBuffers.map { buffer in
                let rowBytes = buffer.length / maxSeqLen
                guard position < maxSeqLen else { return [] }
                return bytes(buffer, offset: position * rowBytes, count: rowBytes)
            }
            let rawBytes = indexerHeadDim * 2
            raw = position < maxSeqLen ? bytes(
                qsaRawIndexKeys[index], offset: position * rawBytes, count: rawBytes
            ) : nil
        }
        return DistributedBackendCheckpoint(
            layer: layer, kind: kind, position: position, currentPosition: state.currentPosition,
            first: first, second: second, qsaRows: rows, rawIndexKey: raw, pleHistory: nil
        )
    }

    func checkpointPLE(state: SessionState) -> DistributedBackendCheckpoint {
        DistributedBackendCheckpoint(
            layer: 1, kind: nil, position: 0, currentPosition: state.currentPosition,
            first: nil, second: nil, qsaRows: [], rawIndexKey: nil,
            pleHistory: bytes(pleState.history)
        )
    }

    func restore(_ checkpoint: DistributedBackendCheckpoint, state: SessionState) {
        state.currentPosition = checkpoint.currentPosition
        if let kind = checkpoint.kind {
            if kind == .gdn {
                gdnPositions[checkpoint.layer] = checkpoint.position
                let index = Self.gdnIndex(checkpoint.layer)
                restore(checkpoint.first, to: state.gdnRecurrentStates[index])
                restore(checkpoint.second, to: state.gdnConvStates[index])
            } else {
                qsaPositions[checkpoint.layer] = checkpoint.position
                let index = Self.qsaIndex(checkpoint.layer)
                let buffers = [
                    state.qsaKCache[index], state.qsaVCache[index],
                    qsaKScales[index], qsaKBiases[index], qsaVScales[index], qsaVBiases[index],
                ]
                for (buffer, row) in zip(buffers, checkpoint.qsaRows) where !row.isEmpty {
                    restore(row, to: buffer, offset: checkpoint.position * (buffer.length / maxSeqLen))
                }
                if let raw = checkpoint.rawIndexKey {
                    restore(raw, to: qsaRawIndexKeys[index], offset: checkpoint.position * indexerHeadDim * 2)
                }
            }
        }
        if let history = checkpoint.pleHistory {
            pleState.reset()
            restore(history, to: pleState.history)
        }
    }

    static func gdnIndex(_ layer: Int) -> Int {
        let mask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }
        return mask.prefix(layer).filter { $0 == 2 }.count
    }

    static func qsaIndex(_ layer: Int) -> Int {
        let mask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }
        return mask.prefix(layer).filter { $0 == 1 }.count
    }

    private func bytes(_ buffer: MTLBuffer, offset: Int = 0, count: Int? = nil) -> [UInt8] {
        let count = count ?? buffer.length
        let pointer = buffer.contents().advanced(by: offset).assumingMemoryBound(to: UInt8.self)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func restore(_ data: [UInt8]?, to buffer: MTLBuffer, offset: Int = 0) {
        guard let data else { return }
        _ = data.withUnsafeBytes { memcpy(buffer.contents().advanced(by: offset), $0.baseAddress!, $0.count) }
    }
}

extension DistributedBackend {
    public func localGDN(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        guard layer >= 0, layer < 48, Self.gdnLayerMask[layer] == 2 else {
            throw DistributedBackendError.unsupported("GDN layer \(layer)")
        }
        guard additionalState.gdnPositions[layer] == position else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: position
            )
        }
        let checkpoint = additionalState.checkpoint(layer: layer, kind: .gdn, state: state)
        do {
            let output = try performGDN(layer: layer, position: position, input: input)
            additionalState.gdnPositions[layer] += 1
            state.currentPosition = position + 1
            return output
        } catch {
            additionalState.restore(checkpoint, state: state)
            throw error
        }
    }

    public func localQSA(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        guard layer >= 0, layer < 48, Self.gdnLayerMask[layer] == 1 else {
            throw DistributedBackendError.unsupported("QSA layer \(layer)")
        }
        guard position >= 0, position < configuration.maxSeqLen else {
            throw DistributedBackendError.invalidPosition(layer: layer, expected: 0, actual: position)
        }
        guard additionalState.qsaPositions[layer] == position else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position
            )
        }
        let checkpoint = additionalState.checkpoint(layer: layer, kind: .qsa, state: state)
        do {
            let output = try performQSA(layer: layer, position: position, input: input)
            additionalState.qsaPositions[layer] += 1
            state.currentPosition = position + 1
            return output
        } catch {
            additionalState.restore(checkpoint, state: state)
            throw error
        }
    }

    func position(layer: Int, kind: Qwen38Geometry.LayerKind) -> Int {
        kind == .gdn ? additionalState.gdnPositions[layer] : additionalState.qsaPositions[layer]
    }

    public func executePLE(
        token: Int, previousTokens: [Int], residual: [Float16],
        transport: any DistributedPLEAllGathering
    ) throws -> [Float16] {
        let wide = configuration.hiddenDim * configuration.hcStreams
        guard residual.count == wide, configuration.pleHeads == 16 else {
            throw DistributedBackendError.invalidShape("PLE")
        }
        let checkpoint = additionalState.checkpointPLE(state: state)
        do {
            let rows = try pleRows(token: token, previousTokens: previousTokens)
            let localHeads = try PLEAssignment.heads(for: rank)
            var local = [Float16]()
            for head in localHeads {
                local.append(contentsOf: try readPLERow(rows[Int(head)]))
            }
            let gathered = try measure(.network, operation: "ple.all_gather") {
                try transport.allGatherPLEFP16(local)
            }
            guard gathered.count == configuration.pleHeads * configuration.pleHeadDim else {
                throw DistributedBackendError.invalidShape("PLE all-gather")
            }
            let prefix = "model.language_model.layers.1.ple"
            let embeddingDim = configuration.pleHeads * configuration.pleHeadDim
            let keyWeights = try placement(
                named: prefix + ".key_proj.weight", shape: [UInt64(wide), UInt64(embeddingDim)],
                logicalRange: nil, logicalDimension: 0
            )
            let keyBuffer = try weightBuffer(
                placement: keyWeights, expectedBytes: wide * (embeddingDim / 64) * 68
            )
            let valueWeights = try placement(
                named: prefix + ".value_proj.weight",
                shape: [UInt64(configuration.hiddenDim), UInt64(embeddingDim)],
                logicalRange: nil, logicalDimension: 0
            )
            let valueBuffer = try weightBuffer(
                placement: valueWeights,
                expectedBytes: configuration.hiddenDim * (embeddingDim / 64) * 68
            )
            let normKey = try bf16Buffer(named: prefix + ".norm_key", shape: [UInt64(wide)], label: "norm_key")
            let normQuery = try bf16Buffer(named: prefix + ".norm_query", shape: [UInt64(wide)], label: "norm_query")
            let normConv = try bf16Buffer(named: prefix + ".norm_conv", shape: [UInt64(wide)], label: "norm_conv")
            let conv = try bf16Buffer(named: prefix + ".conv1d", shape: [UInt64(wide), 4], label: "conv1d")
            try copy(residual.map(Float.init), to: state.wideResidual)
            let gatheredBuffer = try buffer(gathered)
            try gpu("ple.block") { command in
                try MetalOps.encodePLEBlock(
                    context: context, commandBuffer: command,
                    gatheredFP16: gatheredBuffer,
                    keyProjectionTiles: keyBuffer, valueProjectionTiles: valueBuffer,
                    normKeyBF16: normKey, normQueryBF16: normQuery, normConvBF16: normConv,
                    convWeightBF16: conv, wide: state.wideResidual,
                    state: additionalState.pleState, hiddenDim: configuration.hiddenDim,
                    streamCount: configuration.hcStreams
                )
            }
            return floats(state.wideResidual, count: wide).map { Float16($0) }
        } catch {
            additionalState.restore(checkpoint, state: state)
            throw error
        }
    }

    private static let gdnLayerMask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }

    private func performGDN(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        let keyHeads = configuration.gdnLocalKeyHeads * 4
        let valueHeads = configuration.gdnLocalValueHeads * 4
        let qRows = keyHeads * configuration.gdnKeyDim
        let vRows = valueHeads * configuration.gdnValueDim
        let totalRows = qRows * 2 + vRows
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let prefix = "model.language_model.layers.\(layer).linear_attn"
        let ranges = [
            UInt64(Int(rank.rawValue) * localQ),
            UInt64(qRows + Int(rank.rawValue) * localQ),
            UInt64(qRows * 2 + Int(rank.rawValue) * localV),
        ]
        var qkv: [Float] = []
        var convBytes: [UInt8] = []
        for (index, offset) in ranges.enumerated() {
            let rows = index == 2 ? localV : localQ
            qkv += try q8Project(
                name: prefix + ".in_proj_qkv.weight", rows: totalRows,
                columns: configuration.hiddenDim, input: input,
                logicalRange: (offset, UInt64(rows)), logicalDimension: 0
            )
            let conv = try placement(
                named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 4],
                logicalRange: (offset, UInt64(rows)), logicalDimension: 0
            )
            convBytes += try cachedShardData(placement: conv, byteCount: rows * 4 * 2)
        }
        let z = try q8Project(
            name: prefix + ".in_proj_z.weight", rows: vRows,
            columns: configuration.hiddenDim, input: input,
            logicalRange: (UInt64(Int(rank.rawValue) * localV), UInt64(localV)),
            logicalDimension: 0
        )
        let a = try q8Project(
            name: prefix + ".in_proj_a.weight", rows: valueHeads,
            columns: configuration.hiddenDim, input: input,
            logicalRange: (UInt64(Int(rank.rawValue) * configuration.gdnLocalValueHeads), UInt64(configuration.gdnLocalValueHeads)),
            logicalDimension: 0
        )
        let b = try q8Project(
            name: prefix + ".in_proj_b.weight", rows: valueHeads,
            columns: configuration.hiddenDim, input: input,
            logicalRange: (UInt64(Int(rank.rawValue) * configuration.gdnLocalValueHeads), UInt64(configuration.gdnLocalValueHeads)),
            logicalDimension: 0
        )
        let aLog = try bf16Shard(
            named: prefix + ".A_log", count: valueHeads,
            offset: Int(rank.rawValue) * configuration.gdnLocalValueHeads,
            length: configuration.gdnLocalValueHeads
        )
        let dtBias = try bf16Shard(
            named: prefix + ".dt_bias", count: valueHeads,
            offset: Int(rank.rawValue) * configuration.gdnLocalValueHeads,
            length: configuration.gdnLocalValueHeads
        )
        let norm = try bf16Buffer(
            named: prefix + ".norm.weight", shape: [UInt64(configuration.gdnValueDim)], label: "GDN norm"
        )
        let index = DistributedBackendAdditionalState.gdnIndex(layer)
        let xBuffer = try buffer(qkv)
        let convBuffer = try buffer(convBytes)
        let convOutput = try context.makeSharedBuffer(byteCount: qkv.count * 4)
        try gpu("gdn.conv") { command in
            try MetalOps.encodeGDNConvDecode(
                context: context, commandBuffer: command,
                x: xBuffer, state: state.gdnConvStates[index], weightBF16: convBuffer,
                out: convOutput, channels: qkv.count
            )
        }
        let convolved = floats(convOutput, count: qkv.count).map { Float(Float16($0)) }
        var q = Array(convolved[0..<localQ])
        var k = Array(convolved[localQ..<(localQ * 2)])
        gdnNormalize(&q, heads: configuration.gdnLocalKeyHeads, scale: 1 / Float(configuration.gdnKeyDim))
        gdnNormalize(&k, heads: configuration.gdnLocalKeyHeads, scale: 1 / sqrt(Float(configuration.gdnKeyDim)))
        let v = Array(convolved[(localQ * 2)...])
        let decay = a.indices.map { head -> Float in
            let x = a[head] + dtBias[head]
            let softplus = x > 20 ? x : log(1 + exp(x))
            return exp(-exp(aLog[head]) * softplus)
        }
        let beta = b.map { 1 / (1 + exp(-$0)) }
        let y = try context.makeSharedBuffer(byteCount: localV * 4)
        try gpu("gdn.delta") { command in
            try MetalOps.encodeGDNDeltaDecode(
                context: context, commandBuffer: command,
                q: try buffer(q), k: try buffer(k), v: try buffer(v),
                decay: try buffer(decay), beta: try buffer(beta),
                state: state.gdnRecurrentStates[index], y: y,
                localHeads: configuration.gdnLocalValueHeads,
                keyDim: configuration.gdnKeyDim, valueDim: configuration.gdnValueDim
            )
        }
        let readout = floats(y, count: localV).map { Float(Float16($0)) }
        let readoutBuffer = try buffer(readout)
        let zBuffer = try buffer(z)
        let gated = try context.makeSharedBuffer(byteCount: localV * 4)
        try gpu("gdn.norm") { command in
            try MetalOps.encodeGDNPerHeadNorm(
                context: context, commandBuffer: command,
                y: readoutBuffer, z: zBuffer, weightBF16: norm, out: gated,
                vHeads: configuration.gdnLocalValueHeads, headDim: configuration.gdnValueDim
            )
        }
        let gatedValues = floats(gated, count: localV).map {
            Float(Float16($0 / sqrt(Float(configuration.gdnValueDim))))
        }
        return try q8Project(
            name: prefix + ".out_proj.weight", rows: configuration.hiddenDim, columns: vRows,
            input: gatedValues,
            logicalRange: (UInt64(Int(rank.rawValue) * localV), UInt64(localV)),
            logicalDimension: 1
        )
    }

    private func performQSA(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        let prefix = "model.language_model.layers.\(layer).self_attn"
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let globalQHeads = configuration.qsaLocalQHeads * 4
        let globalQ = globalQHeads * 2 * configuration.qsaHeadDim
        let globalKV = 2 * configuration.qsaHeadDim
        let q = try q8Project(
            name: prefix + ".q_proj.weight", rows: globalQ, columns: configuration.hiddenDim,
            input: input,
            logicalRange: (UInt64(Int(rank.rawValue) * localQ), UInt64(localQ)), logicalDimension: 0
        )
        let kvHead = rank.rawValue / 2
        let kvOffset = UInt64(Int(kvHead) * configuration.qsaHeadDim)
        let k = try q8Project(
            name: prefix + ".k_proj.weight", rows: globalKV, columns: configuration.hiddenDim,
            input: input, logicalRange: (kvOffset, UInt64(localKV)), logicalDimension: 0
        )
        let v = try q8Project(
            name: prefix + ".v_proj.weight", rows: globalKV, columns: configuration.hiddenDim,
            input: input, logicalRange: (kvOffset, UInt64(localKV)), logicalDimension: 0
        )
        let indexQuery = try q8Project(
            name: prefix + ".indexer.index_q_proj.weight",
            rows: configuration.indexerHeads * configuration.indexerHeadDim,
            columns: configuration.hiddenDim, input: input
        )
        let indexKey = try q8Project(
            name: prefix + ".indexer.index_k_proj.weight",
            rows: configuration.indexerHeadDim, columns: configuration.hiddenDim, input: input
        )
        let qNorm = try bf16Buffer(named: prefix + ".q_norm", shape: [UInt64(configuration.qsaHeadDim)], label: "q_norm")
        let kNorm = try bf16Buffer(named: prefix + ".k_norm", shape: [UInt64(configuration.qsaHeadDim)], label: "k_norm")
        let iqNorm = try bf16Buffer(
            named: prefix + ".indexer.q_layernorm", shape: [UInt64(configuration.indexerHeadDim)], label: "index q norm"
        )
        let ikNorm = try bf16Buffer(
            named: prefix + ".indexer.k_layernorm", shape: [UInt64(configuration.indexerHeadDim)], label: "index k norm"
        )
        let index = DistributedBackendAdditionalState.qsaIndex(layer)
        let qBuffer = try buffer(q), kBuffer = try buffer(k), vBuffer = try buffer(v)
        try gpu("qsa.kv_write") { command in
            try MetalOps.encodeQSANormRoPEAndKV8Write(
                context: context, commandBuffer: command,
                queryGate: qBuffer, k: kBuffer, v: vBuffer,
                qNormBF16: qNorm, kNormBF16: kNorm,
                kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                kBiases: additionalState.qsaKBiases[index],
                vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                vBiases: additionalState.qsaVBiases[index],
                numQHeads: configuration.qsaLocalQHeads,
                numKVHeads: configuration.qsaLocalKVHeads,
                headDim: configuration.qsaHeadDim,
                rotaryDim: configuration.qsaRotaryDim, position: position
            )
        }
        let rawBuffer = additionalState.qsaRawIndexKeys[index]
        let rawValues = indexKey.map { Float16($0) }
        _ = rawValues.withUnsafeBytes {
            memcpy(rawBuffer.contents().advanced(by: position * configuration.indexerHeadDim * 2), $0.baseAddress!, $0.count)
        }
        let visible = position + 1
        let rawPointer = rawBuffer.contents().bindMemory(to: Float16.self, capacity: visible * configuration.indexerHeadDim)
        let raw = (0..<(visible * configuration.indexerHeadDim)).map { Float(rawPointer[$0]) }
        let rawFloatBuffer = try buffer(raw)
        let scores = try context.makeSharedBuffer(byteCount: ((visible + 3) / 4) * 4)
        try gpu("qsa.indexer_score") { command in
            try MetalOps.encodeQSAIndexerPoolScore(
                context: context, commandBuffer: command,
                qIdx: try buffer(indexQuery), rawKeys: rawFloatBuffer,
                qNormBF16: iqNorm, kNormBF16: ikNorm, scores: scores,
                seqLen: visible, position: position,
                numHeads: configuration.indexerHeads, headDim: configuration.indexerHeadDim,
                blockRatio: configuration.indexerCompressRatio
            )
        }
        let keep = try context.makeSharedBuffer(byteCount: visible)
        try gpu("qsa.indexer_select") { command in
            try MetalOps.encodeQSAIndexerSelect(
                context: context, commandBuffer: command,
                scores: scores, keep: keep, visibleKeys: visible,
                budget: configuration.indexerBudget, blockRatio: configuration.indexerCompressRatio
            )
        }
        let attention = try context.makeSharedBuffer(byteCount: configuration.qsaLocalQHeads * configuration.qsaHeadDim * 4)
        try gpu("qsa.attention") { command in
            try MetalOps.encodeQSASparseAttentionDecode(
                context: context, commandBuffer: command,
                queryGate: qBuffer,
                kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                kBiases: additionalState.qsaKBiases[index],
                vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                vBiases: additionalState.qsaVBiases[index],
                keep: keep, out: attention,
                numQHeads: configuration.qsaLocalQHeads,
                numKVHeads: configuration.qsaLocalKVHeads,
                headDim: configuration.qsaHeadDim, visibleKeys: visible
            )
        }
        let gated = floats(attention, count: configuration.qsaLocalQHeads * configuration.qsaHeadDim)
            .map { Float(Float16($0)) }
        return try q8Project(
            name: prefix + ".o_proj.weight", rows: configuration.hiddenDim,
            columns: globalQHeads * configuration.qsaHeadDim, input: gated,
            logicalRange: (
                UInt64(Int(rank.rawValue) * configuration.qsaLocalQHeads * configuration.qsaHeadDim),
                UInt64(configuration.qsaLocalQHeads * configuration.qsaHeadDim)
            ), logicalDimension: 1
        )
    }

    private func gdnNormalize(_ values: inout [Float], heads: Int, scale: Float) {
        let dim = configuration.gdnKeyDim
        for head in 0..<heads {
            let base = head * dim
            let sum = (0..<dim).reduce(Float(0)) { $0 + values[base + $1] * values[base + $1] }
            let rms = 1 / sqrt(sum / Float(dim) + 1e-6)
            for column in 0..<dim {
                values[base + column] = Float(Float16(values[base + column] * rms * scale))
            }
        }
    }

    private func bf16Shard(named name: String, count: Int, offset: Int, length: Int) throws -> [Float] {
        let placement = try placement(
            named: name, shape: [UInt64(count)],
            logicalRange: (UInt64(offset), UInt64(length)), logicalDimension: 0
        )
        let bytes = try cachedShardData(placement: placement, byteCount: length * 2)
        return (0..<length).map {
            BF16.toFloat(UInt16(bytes[$0 * 2]) | UInt16(bytes[$0 * 2 + 1]) << 8)
        }
    }

    private func pleRows(token: Int, previousTokens: [Int]) throws -> [Int] {
        let constants = configuration.pleConstants
        guard token >= 0, constants.ngramSize == 3,
              constants.offsets.count == 16, constants.vocabularySizes.count == 16,
              constants.layerMultipliers.count == 3
        else { throw DistributedBackendError.invalidPlacement("PLE constants") }
        var context = [token] + previousTokens.suffix(2).reversed()
        context.append(contentsOf: repeatElement(constants.eosTokenID, count: 3 - context.count))
        var resolved = [Int](repeating: constants.eosTokenID, count: 3)
        resolved[0] = token
        var cut = false
        for slot in 1..<3 {
            let value = cut ? -1 : context[slot]
            cut = cut || value < 0 || value == constants.eosTokenID
            resolved[slot] = cut ? constants.eosTokenID : value
        }
        let terms = resolved.indices.map {
            UInt64(bitPattern: Int64(resolved[$0])) &* UInt64(bitPattern: constants.layerMultipliers[$0])
        }
        var rows: [Int] = []
        for order in 2...3 {
            var mixed = terms[0]
            for slot in 1..<order { mixed ^= terms[slot] }
            let base = (order - 2) * 8
            for head in 0..<8 {
                rows.append(Int(mixed % constants.vocabularySizes[base + head] + constants.offsets[base + head]))
            }
        }
        return rows
    }

    private func readPLERow(_ row: Int) throws -> [Float16] {
        let candidates = manifestPlacements(named: "ngram_table").filter {
            guard let range = $0.logicalRange else { return false }
            return row >= 0 && UInt64(row) >= range.offset && UInt64(row) < range.end
        }
        guard let placement = candidates.first, candidates.count == 1,
              placement.shape.dimensions.count == 2,
              placement.shape.dimensions[1] == UInt64(configuration.pleHeadDim),
              let range = placement.logicalRange
        else { throw DistributedBackendError.missingPlacement("ngram_table row \(row)") }
        let rowBytes = configuration.pleHeadDim * 2
        let bytes = try readData(
            placement: placement, offset: (UInt64(row) - range.offset) * UInt64(rowBytes),
            byteCount: rowBytes
        )
        return (0..<configuration.pleHeadDim).map {
            Float16(bitPattern: UInt16(bytes[$0 * 2]) | UInt16(bytes[$0 * 2 + 1]) << 8)
        }
    }

    private func manifestPlacements(named name: String) -> [TensorPlacement] {
        var result: [TensorPlacement] = []
        for placement in packagePlacements where placement.tensor.rawValue == name {
            result.append(placement)
        }
        return result
    }

}
