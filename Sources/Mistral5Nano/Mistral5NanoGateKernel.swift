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

}
