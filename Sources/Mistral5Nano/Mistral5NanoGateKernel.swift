import Foundation
import Metal
import MetalBackend
import Package

/// BF16 gate projection followed by the exact top-10 router.
public final class Mistral5NanoGateKernel {
    private let linear: Mistral5NanoBF16LinearKernel

    public init(context: MetalContext? = nil) throws {
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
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
        return try Mistral5NanoRouterCPU.route(logits: logits, biases: biases)
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        try linear.makeCommandBuffer()
    }

    public func encodeGate(
        weightsBF16: Data, input: [Float], command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        try linear.encodeProjectionFused(
            weights: weightsBF16, input: input,
            rows: Mistral5NanoModelGeometry.routedExperts, command: command)
    }

    public func encodeGateAndDown(
        gateWeightsBF16: Data, downWeightsBF16: Data, input: [Float],
        downRows: Int, downColumns: Int, command: MTLCommandBuffer
    ) throws -> (gate: MTLBuffer, down: MTLBuffer) {
        guard downColumns == input.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "gate/down input width mismatch")
        }
        let outputs = try linear.encodeGEMVBatch(
            weights: [gateWeightsBF16, downWeightsBF16], input: input,
            rows: [Mistral5NanoModelGeometry.routedExperts, downRows],
            command: command)
        return (outputs[0], outputs[1])
    }

    public func routeFromGateBuffer(
        _ gateBuffer: MTLBuffer, biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let pointer = gateBuffer.contents().bindMemory(
            to: Float.self,
            capacity: Mistral5NanoModelGeometry.routedExperts)
        let logits = Array(UnsafeBufferPointer(
            start: pointer,
            count: Mistral5NanoModelGeometry.routedExperts))
        return try Mistral5NanoRouterCPU.route(logits: logits, biases: biases)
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
        let routing = try Mistral5NanoRouterCPU.route(
            logits: outputs[0], biases: biases)
        return (routing, outputs[1])
    }

}
