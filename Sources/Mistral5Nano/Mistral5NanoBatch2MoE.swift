import Foundation
import Metal
import MetalBackend
import Package

/// Local batch-2 MoE stage. Gate/down projections and the shared clamped FFN
/// are batched across two token positions; routed experts are still dispatched
/// once per position because their expert sets differ.
public final class Mistral5NanoMoEFFNBatch2 {
    public struct LocalResult: Sendable {
        public let routingA: Mistral5NanoRouterResult
        public let routingB: Mistral5NanoRouterResult
        public let routedLatentA: [Float]
        public let routedLatentB: [Float]
        public let sharedHiddenA: [Float]
        public let sharedHiddenB: [Float]
    }

    private let context: MetalContext
    private let gemv: Mistral5NanoBatch2GEMV
    private let sharedFFN: Mistral5NanoClampedFFNBatch2
    private let routed: Mistral5NanoRoutedMoE
    private var weightCache: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.gemv = try Mistral5NanoBatch2GEMV(context: resolved)
        self.sharedFFN = try Mistral5NanoClampedFFNBatch2(context: resolved)
        self.routed = try Mistral5NanoRoutedMoE(context: resolved)
    }

    public func local(
        ffnInputA: [Float], ffnInputB: [Float],
        shortcutA: [Float], shortcutB: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        recordAtA: Mistral5NanoExpertRecordProvider,
        recordAtB: Mistral5NanoExpertRecordProvider
    ) throws -> LocalResult {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        guard shortcutA.count == hidden, shortcutB.count == hidden,
            ffnInputA.count == hidden, ffnInputB.count == hidden
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-2 MoE input shape mismatch")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch-2 MoE command")
        }
        let inputABuffer = try gemv.makeFloatBuffer(shortcutA)
        let inputBBuffer = try gemv.makeFloatBuffer(shortcutB)
        guard let gateA = context.device.makeBuffer(
                length: expertCount * 4, options: .storageModeShared),
            let gateB = context.device.makeBuffer(
                length: expertCount * 4, options: .storageModeShared),
            let downA = context.device.makeBuffer(
                length: latentSize * 4, options: .storageModeShared),
            let downB = context.device.makeBuffer(
                length: latentSize * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-2 MoE buffers")
        }
        let gateWeights = try weightBuffer("gate", data: weights.routed.gate)
        let downWeights = try weightBuffer("down", data: weights.routed.down)
        try gemv.encodeGEMV(
            weights: gateWeights, inputA: inputABuffer, inputB: inputBBuffer,
            outputA: gateA, outputB: gateB,
            rows: expertCount, columns: hidden, command: command)
        try gemv.encodeGEMV(
            weights: downWeights, inputA: inputABuffer, inputB: inputBBuffer,
            outputA: downA, outputB: downB,
            rows: latentSize, columns: hidden, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-2 MoE gate/down failed")
        let gatePointerA = gateA.contents().bindMemory(to: Float.self, capacity: expertCount)
        let gatePointerB = gateB.contents().bindMemory(to: Float.self, capacity: expertCount)
        let logitsA = Array(UnsafeBufferPointer(start: gatePointerA, count: expertCount))
        let logitsB = Array(UnsafeBufferPointer(start: gatePointerB, count: expertCount))
        let routingA = try Mistral5NanoRouterCPU.route(
            logits: logitsA, biases: weights.routed.routerBiases)
        let routingB = try Mistral5NanoRouterCPU.route(
            logits: logitsB, biases: weights.routed.routerBiases)
        let downPointerA = downA.contents().bindMemory(to: Float.self, capacity: latentSize)
        let downPointerB = downB.contents().bindMemory(to: Float.self, capacity: latentSize)
        let latentA = Array(UnsafeBufferPointer(start: downPointerA, count: latentSize))
        let latentB = Array(UnsafeBufferPointer(start: downPointerB, count: latentSize))
        let routedLatentA = try routed.routedExperts(
            latent: latentA, routing: routingA, recordAt: recordAtA)
        let routedLatentB = try routed.routedExperts(
            latent: latentB, routing: routingB, recordAt: recordAtB)
        let shared = try sharedFFN.forward(
            inputA: ffnInputA, inputB: ffnInputB, weights: weights.shared)
        return LocalResult(
            routingA: routingA, routingB: routingB,
            routedLatentA: routedLatentA, routedLatentB: routedLatentB,
            sharedHiddenA: shared.a, sharedHiddenB: shared.b)
    }

    private func weightBuffer(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache[key] { return cached }
        let buffer = try gemv.makeWeightBuffer(data)
        weightCache[key] = buffer
        return buffer
    }
}
