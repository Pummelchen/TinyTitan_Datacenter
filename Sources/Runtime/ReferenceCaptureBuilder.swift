import Foundation

public enum ReferenceCaptureBuilderError: Error, Equatable, Sendable {
    case invalidToken(Int)
    case invalidPosition(Int)
    case positionCoverage
    case duplicateEntry(position: Int, name: String)
    case missingValues(position: Int, name: String)
    case invalidDiscreteValue(position: Int, name: String)
}

public extension ReferenceCapture {
    init(
        trace: ReferenceTrace, promptTokenIDs: [Int32], generatedTokenIDs: [Int32],
        logitsByPosition: [Int: [Float]] = [:]
    ) throws {
        let expectedTokens = promptTokenIDs + generatedTokenIDs.dropLast()
        guard !expectedTokens.isEmpty else { throw ReferenceCaptureBuilderError.positionCoverage }
        var builders = [Int: PositionBuilder](
            minimumCapacity: expectedTokens.count)
        for entry in trace.layers {
            guard let position = entry.position else { continue }
            guard expectedTokens.indices.contains(position) else {
                throw ReferenceCaptureBuilderError.invalidPosition(position)
            }
            if position < promptTokenIDs.count - 1, entry.name == "final.mixer" { continue }
            var builder =
                builders[position]
                ?? PositionBuilder(
                    position: position, inputTokenID: expectedTokens[position])
            try builder.add(entry)
            builders[position] = builder
        }
        guard builders.count == expectedTokens.count else {
            throw ReferenceCaptureBuilderError.positionCoverage
        }
        for (position, logits) in logitsByPosition.sorted(by: { $0.key < $1.key }) {
            if position < promptTokenIDs.count - 1 { continue }
            guard expectedTokens.indices.contains(position), logits.count == trace.vocabSize,
                logits.allSatisfy(\.isFinite)
            else { throw ReferenceCaptureBuilderError.missingValues(position: position, name: "final.logits") }
            builders[position]?.tensors.append(
                ReferenceTensor(
                    name: "final.logits", quantity: .logits, values: logits))
        }
        if logitsByPosition.isEmpty, !trace.finalLogits.isEmpty, let last = expectedTokens.indices.last,
            Self.shouldCaptureLastLogit(position: last, policy: trace.policy)
        {
            builders[last]?.tensors.append(
                ReferenceTensor(
                    name: "final.logits", quantity: .logits, values: trace.finalLogits))
        }
        self.init(
            promptTokenIDs: promptTokenIDs, generatedTokenIDs: generatedTokenIDs,
            positions: try expectedTokens.indices.map {
                guard let builder = builders[$0] else {
                    throw ReferenceCaptureBuilderError.positionCoverage
                }
                return builder.capture()
            })
    }

    fileprivate static func shouldCaptureLastLogit(
        position: Int, policy: ReferenceTrace.RetentionPolicy
    ) -> Bool {
        switch policy {
        case .full: true
        case .bounded(let selectedPositions, _): selectedPositions.contains(position)
        }
    }
}

extension ReferencePosition {
    init(trace: ReferenceTrace, position: Int, tokenID: Int32, finalPromptPosition: Int) throws {
        var builder = PositionBuilder(position: position, inputTokenID: tokenID)
        for entry in trace.layers {
            guard entry.position == position else { throw ReferenceCaptureBuilderError.positionCoverage }
            if position < finalPromptPosition, entry.name == "final.mixer" { continue }
            try builder.add(entry)
        }
        guard !trace.layers.isEmpty else { throw ReferenceCaptureBuilderError.positionCoverage }
        if position >= finalPromptPosition,
            ReferenceCapture.shouldCaptureLastLogit(position: position, policy: trace.policy)
        {
            guard trace.finalLogits.count == trace.vocabSize, trace.finalLogits.allSatisfy(\.isFinite) else {
                throw ReferenceCaptureBuilderError.missingValues(position: position, name: "final.logits")
            }
            builder.tensors.append(ReferenceTensor(name: "final.logits", quantity: .logits, values: trace.finalLogits))
        }
        self = builder.capture()
    }
}

private struct PositionBuilder {
    let position: Int
    let inputTokenID: Int32
    var tensors: [ReferenceTensor] = []
    var routes: [Int: [UInt32]] = [:]
    var qsa: [Int: [UInt32]] = [:]
    var ple: PLEParityDecision?
    private var names: Set<String> = []

    mutating func add(_ entry: ReferenceTrace.LayerEntry) throws {
        if !entry.routes.isEmpty {
            guard routes[entry.layer] == nil else {
                throw ReferenceCaptureBuilderError.duplicateEntry(position: position, name: entry.name)
            }
            routes[entry.layer] = try entry.routes.map {
                guard let id = UInt32(exactly: $0.expertID) else {
                    throw ReferenceCaptureBuilderError.invalidDiscreteValue(
                        position: position, name: entry.name)
                }
                return id
            }
        }
        if !entry.qsaSelections.isEmpty {
            guard qsa[entry.layer] == nil else {
                throw ReferenceCaptureBuilderError.duplicateEntry(position: position, name: entry.name)
            }
            qsa[entry.layer] = try entry.qsaSelections.map {
                guard let id = UInt32(exactly: $0) else {
                    throw ReferenceCaptureBuilderError.invalidDiscreteValue(
                        position: position, name: entry.name)
                }
                return id
            }
        }
        if entry.name == "ple.rows" {
            guard ple == nil, !entry.valuesOmitted,
                entry.values.allSatisfy({ $0.isFinite })
            else {
                throw ReferenceCaptureBuilderError.missingValues(position: position, name: entry.name)
            }
            ple = PLEParityDecision(inputTokenID: inputTokenID, rowIDs: try entry.exactPLERowIDs())
            return
        }
        if entry.valuesOmitted || !isCommonTensor(entry.name) { return }
        let name = normalizedName(entry)
        guard !names.contains(name), entry.values.allSatisfy(\.isFinite) else {
            throw ReferenceCaptureBuilderError.duplicateEntry(position: position, name: name)
        }
        names.insert(name)
        let quantity: ReferenceQuantity =
            switch entry.name {
            case "qsa.selection": .qsaScore
            case "router.logits", "mlp.routed.gate", "mlp.routed.up": .fp32
            default: .fp16
            }
        tensors.append(ReferenceTensor(name: name, quantity: quantity, values: entry.values))
    }

    func capture() -> ReferencePosition {
        ReferencePosition(
            position: position, inputTokenID: inputTokenID, tensors: tensors,
            routes: routes, qsa: qsa, ple: ple)
    }

    private func isCommonTensor(_ name: String) -> Bool {
        let exact: Set<String> = [
            "embedding.repeated", "entry", "attention.hc_read", "attention.output",
            "attention.residual", "mlp.hc_read", "mlp.output", "mlp.routed.activations",
            "mlp.routed.gate", "mlp.routed.up", "router.top10",
            "router.logits", "qsa.selection", "ple.gather", "ple.key", "ple.value",
            "ple.gated", "ple.convolution", "final.mixer"
        ]
        return exact.contains(name)
    }

    private func normalizedName(_ entry: ReferenceTrace.LayerEntry) -> String {
        if entry.layer < 0 || entry.name == "final.mixer" { return entry.name }
        switch entry.name {
        case "router.top10": return "layer\(entry.layer).router.weights"
        case "qsa.selection": return "layer\(entry.layer).qsa.scores"
        default: return "layer\(entry.layer).\(entry.name)"
        }
    }
}
