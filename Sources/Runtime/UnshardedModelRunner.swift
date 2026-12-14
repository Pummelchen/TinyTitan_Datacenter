import Foundation

public enum UnshardedModelRunnerError: Error, Equatable, Sendable {
    case missingWeightStore
    case invalidPosition(expected: Int, actual: Int)
    case invalidToken(Int)
    case emptyPrefill
    case invalidChunkSize(Int)
    case contextOverflow
}

public struct UnshardedForwardResult: Equatable, Sendable {
    public let outputToken: Int
    public let finalLogits: [Float]
}

public final class UnshardedModelRunner {
    public static let missingOperators: [String] = []

    public static let maximumContextLength = 32768

    public let geometry: Qwen38Geometry
    private let weightStore: (any UnshardedWeightProviding)?

    public init(geometry: Qwen38Geometry, weightStore: (any UnshardedWeightProviding)? = nil) {
        self.geometry = geometry
        self.weightStore = weightStore
    }

    public func forward(
        token: Int,
        position: Int,
        state: UnshardedSessionState,
        trace: inout ReferenceTrace
    ) throws -> UnshardedForwardResult {
        try validateForward(token: token, position: position, state: state)
        return try transactionalForward(token: token, position: position, state: state, trace: &trace)
    }

    public func prefill(
        tokens: [Int],
        chunkSize: Int = 128,
        state: UnshardedSessionState,
        trace: inout ReferenceTrace,
        consume: ((UnshardedForwardResult) throws -> Void)? = nil
    ) throws -> [Int] {
        try prefill(
            tokens: tokens, chunkSize: chunkSize, state: state, trace: &trace,
            drainTrace: nil, consume: consume)
    }

    func prefill(
        tokens: [Int],
        chunkSize: Int = 128,
        state: UnshardedSessionState,
        trace: inout ReferenceTrace,
        drainTrace: ((Int, Int, inout ReferenceTrace) throws -> Void)?,
        consume: ((UnshardedForwardResult) throws -> Void)? = nil
    ) throws -> [Int] {
        try validatePrefill(tokens: tokens, chunkSize: chunkSize, state: state)
        let savedState = state.snapshot()
        let savedTrace = trace
        do {
            var outputTokens: [Int] = []
            outputTokens.reserveCapacity(tokens.count)
            for start in stride(from: 0, to: tokens.count, by: chunkSize) {
                let end = min(start + chunkSize, tokens.count)
                for token in tokens[start..<end] {
                    let result = try performForward(
                        token: token, position: state.nextPosition, state: state, trace: &trace
                    )
                    try drainTrace?(token, state.nextPosition - 1, &trace)
                    try consume?(result)
                    outputTokens.append(result.outputToken)
                }
            }
            return outputTokens
        } catch {
            state.restore(savedState)
            trace = savedTrace
            throw error
        }
    }

    private func transactionalForward(
        token: Int, position: Int, state: UnshardedSessionState, trace: inout ReferenceTrace
    ) throws -> UnshardedForwardResult {
        let savedState = state.snapshot()
        let savedTrace = trace
        do {
            return try performForward(token: token, position: position, state: state, trace: &trace)
        } catch {
            state.restore(savedState)
            trace = savedTrace
            throw error
        }
    }

    private func performForward(
        token: Int,
        position: Int,
        state: UnshardedSessionState,
        trace: inout ReferenceTrace
    ) throws -> UnshardedForwardResult {
        try validateForward(token: token, position: position, state: state)
        guard let weights = weightStore else { throw UnshardedModelRunnerError.missingWeightStore }
        let embedding = try weights.embeddingRow(tokenID: token)
        guard embedding.count == geometry.hiddenDim else {
            throw UnshardedOperatorError.invalidShape("embedding")
        }
        state.residual = (0..<geometry.hcStreams).flatMap { _ in embedding.map(Float16.init) }
        try record(&trace, layer: -1, position: position, name: "embedding.repeated", values: embedding)
        for layer in geometry.layerKinds.indices {
            let prefix = "model.language_model.layers.\(layer)"
            try detail(
                &trace, layer: layer, position: position, name: "entry",
                values: state.residual.map(Float.init))
            if layer == 1 {
                try runPLE(weights: weights, token: token, position: position, state: state, trace: &trace, prefix: prefix)
            }
            let attentionRead = try hcRead(weights: weights, prefix: prefix + ".attn_hyper_connection", state: state)
            try detail(&trace, layer: layer, position: position, name: "attention.hc_read", values: attentionRead.input)
            let attentionOutput: [Float]
            switch geometry.layerKinds[layer] {
            case .gdn:
                attentionOutput = try runGDN(
                    weights: weights, input: attentionRead.input, layer: layer,
                    position: position, state: state, trace: &trace, prefix: prefix
                )
            case .qsa:
                attentionOutput = try runQSA(
                    weights: weights, input: attentionRead.input, layer: layer,
                    position: position, state: state, trace: &trace, prefix: prefix
                )
            }
            try detail(&trace, layer: layer, position: position, name: "attention.output", values: attentionOutput)
            state.residual = try hcWrite(
                weights: weights, prefix: prefix + ".attn_hyper_connection",
                normalized: attentionRead.normalized, blockOutput: attentionOutput, state: state
            )
            try detail(&trace, layer: layer, position: position, name: "attention.residual", values: state.residual.map(Float.init))

            let mlpRead = try hcRead(weights: weights, prefix: prefix + ".mlp_hyper_connection", state: state)
            try detail(&trace, layer: layer, position: position, name: "mlp.hc_read", values: mlpRead.input)
            let routerLogits = try weights.q8GEMVUnrounded(
                named: prefix + ".mlp.gate.weight", rows: geometry.expertCount,
                columns: geometry.hiddenDim, input: mlpRead.input)
            let routes = try UnshardedMath.route(logits: routerLogits, topK: geometry.topKExperts)
            try trace.record(
                layer: layer, position: position, name: "router.top10", values: routes.map(\.weight), routes: routes
            )
            try detail(&trace, layer: layer, position: position, name: "router.logits", values: routerLogits)
            var routed = [Float](repeating: 0, count: geometry.hiddenDim)
            var routedGate: [Float] = []
            var routedUp: [Float] = []
            var routedActivations: [Float] = []
            routedGate.reserveCapacity(routes.count * geometry.expertIntermediate)
            routedUp.reserveCapacity(routes.count * geometry.expertIntermediate)
            routedActivations.reserveCapacity(routes.count * geometry.expertIntermediate)
            for route in routes {
                let expert = try weights.readWholeExpert(layer: layer, expert: route.expertID)
                let result = try UnshardedOperators.routedExpertDetailed(
                    input: mlpRead.input, expert: expert, route: route, geometry: geometry
                )
                routedGate.append(contentsOf: result.gate)
                routedUp.append(contentsOf: result.up)
                routedActivations.append(contentsOf: result.activations)
                for column in routed.indices { routed[column] += result.contribution[column] }
            }
            try detail(&trace, layer: layer, position: position, name: "mlp.routed.gate", values: routedGate)
            try detail(&trace, layer: layer, position: position, name: "mlp.routed.up", values: routedUp)
            try detail(
                &trace, layer: layer, position: position,
                name: "mlp.routed.activations", values: routedActivations)
            routed = routed.map { Float(Float16($0)) }
            try detail(&trace, layer: layer, position: position, name: "mlp.routed", values: routed)
            let sharedGate = try project(
                weights, prefix + ".mlp.shared_expert.gate_proj.weight",
                geometry.expertIntermediate, geometry.hiddenDim, mlpRead.input
            )
            let sharedUp = try project(
                weights, prefix + ".mlp.shared_expert.up_proj.weight",
                geometry.expertIntermediate, geometry.hiddenDim, mlpRead.input
            )
            let sharedHidden = sharedGate.indices.map {
                Float(Float16(sharedGate[$0] / (1 + exp(-sharedGate[$0])) * sharedUp[$0]))
            }
            let shared = try project(
                weights, prefix + ".mlp.shared_expert.down_proj.weight",
                geometry.hiddenDim, geometry.expertIntermediate, sharedHidden
            )
            let gateLogit = try project(
                weights, prefix + ".mlp.shared_expert_gate.weight", 1, geometry.hiddenDim, mlpRead.input
            )[0]
            let mlpOutput = UnshardedMath.addShared(routed: routed, shared: shared, gateLogit: gateLogit)
            try detail(&trace, layer: layer, position: position, name: "mlp.shared", values: shared)
            try detail(&trace, layer: layer, position: position, name: "mlp.output", values: mlpOutput)
            state.residual = try hcWrite(
                weights: weights, prefix: prefix + ".mlp_hyper_connection",
                normalized: mlpRead.normalized, blockOutput: mlpOutput, state: state
            )
            try detail(&trace, layer: layer, position: position, name: "mlp.residual", values: state.residual.map(Float.init))
        }
        let final = try hcRead(
            weights: weights, prefix: "model.language_model.hyper_connection_mixer", state: state
        )
        try trace.record(layer: 48, position: position, name: "final.mixer", values: final.input)
        var logits = [Float](repeating: 0, count: geometry.vocabSize)
        for row in logits.indices {
            let weight = try weights.lmHeadRow(tokenID: row)
            guard weight.count == geometry.hiddenDim else { throw UnshardedOperatorError.invalidShape("LM head") }
            var value: Float = 0
            for column in weight.indices { value += weight[column] * final.input[column] }
            logits[row] = value
        }
        try trace.setFinalLogits(logits)
        state.nextPosition += 1
        return UnshardedForwardResult(outputToken: try UnshardedMath.greedyArgmax(logits), finalLogits: logits)
    }

    func validatePrefill(tokens: [Int], chunkSize: Int, state: UnshardedSessionState) throws {
        guard !tokens.isEmpty else { throw UnshardedModelRunnerError.emptyPrefill }
        guard chunkSize > 0 else { throw UnshardedModelRunnerError.invalidChunkSize(chunkSize) }
        guard state.nextPosition >= 0,
            tokens.count <= Self.maximumContextLength - state.nextPosition
        else { throw UnshardedModelRunnerError.contextOverflow }
        for token in tokens {
            guard token >= 0, token < geometry.vocabSize else { throw UnshardedModelRunnerError.invalidToken(token) }
        }
    }

    private func validateForward(token: Int, position: Int, state: UnshardedSessionState) throws {
        guard position == state.nextPosition else {
            throw UnshardedModelRunnerError.invalidPosition(expected: state.nextPosition, actual: position)
        }
        guard position >= 0, position < Self.maximumContextLength else {
            throw UnshardedModelRunnerError.contextOverflow
        }
        guard token >= 0, token < geometry.vocabSize else { throw UnshardedModelRunnerError.invalidToken(token) }
    }

    private func runPLE(
        weights: any UnshardedWeightProviding, token: Int, position: Int,
        state: UnshardedSessionState, trace: inout ReferenceTrace, prefix: String
    ) throws {
        let gather = try weights.pleGather(token: token, previousTokens: state.pleTokens)
        guard gather.rows.count == geometry.pleHeads,
            gather.values.count == geometry.pleHeads * geometry.pleHeadDim
        else { throw UnshardedOperatorError.invalidShape("PLE gather") }
        let embedding = gather.values.map(Float.init)
        let key = try project(weights, prefix + ".ple.key_proj.weight", geometry.hcStreams * geometry.hiddenDim, embedding.count, embedding)
        let value = try project(weights, prefix + ".ple.value_proj.weight", geometry.hiddenDim, embedding.count, embedding)
        let result = try UnshardedOperators.ple(
            residual: state.residual, history: state.pleHistory, key: key, value: value,
            normKey: try weights.bf16Vector(named: prefix + ".ple.norm_key", expectedCount: geometry.hcStreams * geometry.hiddenDim),
            normQuery: try weights.bf16Vector(named: prefix + ".ple.norm_query", expectedCount: geometry.hcStreams * geometry.hiddenDim),
            normConv: try weights.bf16Vector(named: prefix + ".ple.norm_conv", expectedCount: geometry.hcStreams * geometry.hiddenDim),
            convolutionWeight: try weights.bf16Vector(
                named: prefix + ".ple.conv1d", expectedCount: geometry.hcStreams * geometry.hiddenDim * geometry.pleConvKernelSize
            ), geometry: geometry
        )
        try detail(&trace, layer: 1, position: position, name: "ple.gather", values: embedding, pleRows: gather.rows.count)
        try trace.recordPLERows(layer: 1, position: position, rows: gather.rows)
        try detail(&trace, layer: 1, position: position, name: "ple.key", values: key)
        try detail(&trace, layer: 1, position: position, name: "ple.value", values: value)
        try detail(&trace, layer: 1, position: position, name: "ple.gated", values: result.gated)
        try detail(&trace, layer: 1, position: position, name: "ple.normalized", values: result.normalized)
        try detail(&trace, layer: 1, position: position, name: "ple.convolution", values: result.convolution)
        state.residual = result.residual
        try state.appendPLE(token: token, normalized: result.normalized.map { Float16($0) })
        try detail(&trace, layer: 1, position: position, name: "ple.residual", values: state.residual.map(Float.init))
    }

    private func runGDN(
        weights: any UnshardedWeightProviding, input: [Float], layer: Int, position: Int,
        state: UnshardedSessionState, trace: inout ReferenceTrace, prefix: String
    ) throws -> [Float] {
        let channels = geometry.gdnKeyHeads * geometry.gdnKeyDim * 2 + geometry.gdnValueHeads * geometry.gdnValueDim
        let values = geometry.gdnValueHeads * geometry.gdnValueDim
        let qkv = try project(weights, prefix + ".linear_attn.in_proj_qkv.weight", channels, geometry.hiddenDim, input)
        let z = try project(weights, prefix + ".linear_attn.in_proj_z.weight", values, geometry.hiddenDim, input)
        let a = try project(weights, prefix + ".linear_attn.in_proj_a.weight", geometry.gdnValueHeads, geometry.hiddenDim, input)
        let b = try project(weights, prefix + ".linear_attn.in_proj_b.weight", geometry.gdnValueHeads, geometry.hiddenDim, input)
        let result = try UnshardedOperators.gdn(
            qkv: qkv, z: z, a: a, b: b,
            convolutionWeight: try weights.bf16Vector(named: prefix + ".linear_attn.conv1d.weight", expectedCount: channels * 4),
            aLog: try weights.bf16Vector(named: prefix + ".linear_attn.A_log", expectedCount: geometry.gdnValueHeads),
            dtBias: try weights.bf16Vector(named: prefix + ".linear_attn.dt_bias", expectedCount: geometry.gdnValueHeads),
            normWeight: try weights.bf16Vector(named: prefix + ".linear_attn.norm.weight", expectedCount: geometry.gdnValueDim),
            state: state.gdn(layer: layer), geometry: geometry
        )
        try detail(&trace, layer: layer, position: position, name: "gdn.qkv", values: qkv)
        try detail(&trace, layer: layer, position: position, name: "gdn.convolution", values: result.convolution)
        try detail(&trace, layer: layer, position: position, name: "gdn.decay", values: result.decay)
        try detail(&trace, layer: layer, position: position, name: "gdn.beta", values: result.beta)
        try detail(&trace, layer: layer, position: position, name: "gdn.recurrence_output", values: result.recurrenceOutput)
        try detail(&trace, layer: layer, position: position, name: "gdn.gated", values: result.output)
        return try project(weights, prefix + ".linear_attn.out_proj.weight", geometry.hiddenDim, values, result.output)
    }

    private func runQSA(
        weights: any UnshardedWeightProviding, input: [Float], layer: Int, position: Int,
        state: UnshardedSessionState, trace: inout ReferenceTrace, prefix: String
    ) throws -> [Float] {
        let values = geometry.qsaKVHeads * geometry.qsaHeadDim
        let queryGate = try project(
            weights, prefix + ".self_attn.q_proj.weight", geometry.qsaHeads * 2 * geometry.qsaHeadDim,
            geometry.hiddenDim, input
        )
        let keys = try project(weights, prefix + ".self_attn.k_proj.weight", values, geometry.hiddenDim, input)
        let v = try project(weights, prefix + ".self_attn.v_proj.weight", values, geometry.hiddenDim, input)
        let indexQuery = try project(
            weights, prefix + ".self_attn.indexer.index_q_proj.weight",
            geometry.indexerHeads * geometry.indexerHeadDim, geometry.hiddenDim, input
        )
        let indexKey = try project(
            weights, prefix + ".self_attn.indexer.index_k_proj.weight", geometry.indexerHeadDim, geometry.hiddenDim, input
        )
        let result = try UnshardedOperators.qsa(
            queryGate: queryGate, keys: keys, values: v, indexQuery: indexQuery, indexKey: indexKey,
            queryNorm: try weights.bf16Vector(named: prefix + ".self_attn.q_norm", expectedCount: geometry.qsaHeadDim),
            keyNorm: try weights.bf16Vector(named: prefix + ".self_attn.k_norm", expectedCount: geometry.qsaHeadDim),
            indexQueryNorm: try weights.bf16Vector(
                named: prefix + ".self_attn.indexer.q_layernorm", expectedCount: geometry.indexerHeadDim
            ),
            indexKeyNorm: try weights.bf16Vector(
                named: prefix + ".self_attn.indexer.k_layernorm", expectedCount: geometry.indexerHeadDim
            ), layer: layer, position: position, state: state, geometry: geometry
        )
        try detail(&trace, layer: layer, position: position, name: "qsa.query_gate", values: queryGate)
        try detail(&trace, layer: layer, position: position, name: "qsa.current_keys", values: result.normalizedKeys)
        try detail(
            &trace, layer: layer, position: position, name: "qsa.selection",
            values: result.scores, qsaSelections: result.selections
        )
        try detail(&trace, layer: layer, position: position, name: "qsa.gated", values: result.output)
        return try project(
            weights, prefix + ".self_attn.o_proj.weight", geometry.hiddenDim,
            geometry.qsaHeads * geometry.qsaHeadDim, result.output
        )
    }

    private func hcRead(
        weights: any UnshardedWeightProviding, prefix: String, state: UnshardedSessionState
    ) throws -> UnshardedHCReadOutput {
        let wide = geometry.hcStreams * geometry.hiddenDim
        return try UnshardedOperators.hcRead(
            residual: state.residual,
            norm: try weights.bf16Vector(named: prefix + ".hc_norm", expectedCount: wide),
            hiddenDim: geometry.hiddenDim, streams: geometry.hcStreams, lowRank: geometry.hcLowRank,
            down: { try project(weights, prefix + ".input_mix_weight_down.weight", geometry.hcLowRank, wide, $0) },
            up: { try project(weights, prefix + ".input_mix_weight_up.weight", wide, geometry.hcLowRank, $0) }
        )
    }

    private func hcWrite(
        weights: any UnshardedWeightProviding, prefix: String,
        normalized: [Float], blockOutput: [Float], state: UnshardedSessionState
    ) throws -> [Float16] {
        try UnshardedOperators.hcWrite(
            residual: state.residual, normalized: normalized, blockOutput: blockOutput,
            hiddenDim: geometry.hiddenDim, streams: geometry.hcStreams,
            inject: {
                try project(
                    weights, prefix + ".block_inject_weight.weight", geometry.hcStreams,
                    geometry.hcStreams * geometry.hiddenDim, $0
                )
            }
        )
    }

    private func project(
        _ weights: any UnshardedWeightProviding, _ name: String,
        _ rows: Int, _ columns: Int, _ input: [Float]
    ) throws -> [Float] {
        let roundedInput = input.map { Float(Float16($0)) }
        let output = try weights.q8GEMV(named: name, rows: rows, columns: columns, input: roundedInput)
        guard output.count == rows else { throw UnshardedOperatorError.invalidShape(name) }
        return output.map { Float(Float16($0)) }
    }

    private func detail(
        _ trace: inout ReferenceTrace, layer: Int, position: Int, name: String,
        values: [Float], qsaSelections: [Int] = [], pleRows: Int? = nil
    ) throws {
        if trace.shouldRecordDetail(layer: layer, position: position, name: name) {
            try trace.record(
                layer: layer, position: position, name: name, values: values,
                qsaSelections: qsaSelections, pleRows: pleRows
            )
        }
    }

    private func record(
        _ trace: inout ReferenceTrace, layer: Int, position: Int, name: String, values: [Float]
    ) throws {
        try trace.record(layer: layer, position: position, name: name, values: values)
    }
}
