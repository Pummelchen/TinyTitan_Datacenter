import Foundation
import Metal
import MetalBackend
import Package

/// BF16 gate projection followed by the exact top-10 router.
public final class Mistral5NanoGateKernel {
    private let linear: Mistral5NanoBF16LinearKernel
    private let router: Mistral5NanoRouterKernel

    public init(context: MetalContext? = nil) throws {
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.router = try Mistral5NanoRouterKernel()
    }

    public func gateLogits(weightsBF16: Data, input: [Float]) throws -> [Float] {
        let rows = Mistral5NanoModelGeometry.routedExperts
        let columns = Mistral5NanoModelGeometry.hiddenSize
        return try linear.gemv(
            weights: weightsBF16, input: input, rows: rows, columns: columns)
    }

    public func route(
        weightsBF16: Data, input: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let logits = try gateLogits(weightsBF16: weightsBF16, input: input)
        return try router.route(logits: logits, biases: biases)
    }

    public func routeAndDown(
        gateWeightsBF16: Data, downWeightsBF16: Data, input: [Float],
        biases: [Float], downRows: Int, downColumns: Int
    ) throws -> (routing: Mistral5NanoRouterResult, down: [Float]) {
        guard downColumns == input.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "gate/down input width mismatch")
        }
        let outputs = try linear.gemvBatch(
            weights: [gateWeightsBF16, downWeightsBF16],
            input: input,
            rows: [Mistral5NanoModelGeometry.routedExperts, downRows])
        let routing = try router.route(
            logits: outputs[0], biases: biases)
        return (routing, outputs[1])
    }

}
