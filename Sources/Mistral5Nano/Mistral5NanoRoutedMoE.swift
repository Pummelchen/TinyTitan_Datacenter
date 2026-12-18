import Foundation
import MetalBackend
import Package

public struct Mistral5NanoRoutedMoEWeights: Sendable {
    public let gate: Data
    public let routerBiases: [Float]
    public let down: Data
    public let latentNorm: Data
    public let up: Data

    public init(
        gate: Data, routerBiases: [Float], down: Data,
        latentNorm: Data, up: Data
    ) {
        self.gate = gate
        self.routerBiases = routerBiases
        self.down = down
        self.latentNorm = latentNorm
        self.up = up
    }
}

public typealias Mistral5NanoExpertRecordProvider = (Int) throws -> Data

/// Routed latent-MoE stages. The expert result is a per-rank channel-sliced
/// latent partial; callers must sum it across the four ranks before
/// `normAndUp`. This is why the stages are exposed separately.
public final class Mistral5NanoRoutedMoE {
    private let gate: Mistral5NanoGateKernel
    private let downLinear: Mistral5NanoBF16LinearKernel
    private let upLinear: Mistral5NanoBF16LinearKernel
    private let rmsNorm: Mistral5NanoRMSNormKernel
    private let experts: Mistral5NanoExpertKernel

    public init(context: MetalContext? = nil) throws {
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.gate = try Mistral5NanoGateKernel(context: resolvedContext)
        self.downLinear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.upLinear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.rmsNorm = try Mistral5NanoRMSNormKernel()
        self.experts = try Mistral5NanoExpertKernel()
    }

    public func route(
        weights: Mistral5NanoRoutedMoEWeights, shortcut: [Float]
    ) throws -> Mistral5NanoRouterResult {
        try gate.route(
            weightsBF16: weights.gate, input: shortcut,
            biases: weights.routerBiases)
    }

    public func down(
        weights: Mistral5NanoRoutedMoEWeights, input: [Float]
    ) throws -> [Float] {
        try downLinear.gemv(
            weights: weights.down, input: input,
            rows: Mistral5NanoModelGeometry.expertLatentSize,
            columns: Mistral5NanoModelGeometry.hiddenSize)
    }

    public func routedExperts(
        latent: [Float],
        routing: Mistral5NanoRouterResult,
        recordAt: Mistral5NanoExpertRecordProvider
    ) throws -> [Float] {
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard routing.expertIDs.count == topK, routing.weights.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "routed experts require \(topK) ids and weights")
        }
        var table = Data()
        table.reserveCapacity(
            topK * Int(Mistral5NanoLayout.expertRecordBytes))
        for id in routing.expertIDs {
            try table.append(recordAt(id))
        }
        return try experts.forwardTopK(
            records: table, weights: routing.weights, input: latent)
    }

    public func normAndUp(
        weights: Mistral5NanoRoutedMoEWeights, latent: [Float]
    ) throws -> [Float] {
        let normalized = try rmsNorm.norm(
            input: latent, weightBF16: weights.latentNorm,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps))
        return try upLinear.gemv(
            weights: weights.up, input: normalized,
            rows: Mistral5NanoModelGeometry.hiddenSize,
            columns: Mistral5NanoModelGeometry.expertLatentSize)
    }
}
