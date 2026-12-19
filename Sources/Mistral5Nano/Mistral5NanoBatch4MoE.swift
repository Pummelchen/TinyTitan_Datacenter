import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoBatch4MoELocal: Sendable {
    public let routing: [Mistral5NanoRouterResult]
    public let routedLatent: [[Float]]
    public let sharedHidden: [[Float]]
}

/// Local batch-4 MoE stage. Gate/down projections and the shared clamped FFN
/// are batched across four token positions; routed experts remain per-position.
public final class Mistral5NanoMoEFFNBatch4 {
    private let context: MetalContext
    private let gemv: Mistral5NanoBatch4GEMV
    private let routed: Mistral5NanoRoutedMoE
    private let sharedFFN: Mistral5NanoClampedFFNBatch4
    private var weightCache: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.gemv = try Mistral5NanoBatch4GEMV(context: resolved)
        self.routed = try Mistral5NanoRoutedMoE(context: resolved)
        self.sharedFFN = try Mistral5NanoClampedFFNBatch4(context: resolved)
    }

    public func local(
        ffnInputs: [[Float]], shortcuts: [[Float]],
        weights: Mistral5NanoMoEFFNWeights,
        recordA: @escaping Mistral5NanoExpertRecordProvider,
        recordB: @escaping Mistral5NanoExpertRecordProvider,
        recordC: @escaping Mistral5NanoExpertRecordProvider,
        recordD: @escaping Mistral5NanoExpertRecordProvider
    ) throws -> Mistral5NanoBatch4MoELocal {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        guard ffnInputs.count == 4, shortcuts.count == 4,
            ffnInputs.allSatisfy({ $0.count == hidden }),
            shortcuts.allSatisfy({ $0.count == hidden })
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid batch-4 MoE input shape")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot create batch-4 MoE command")
        }
        let inputBuffers = try shortcuts.map { try gemv.makeFloatBuffer($0) }
        var gateBuffers: [MTLBuffer] = []
        var downBuffers: [MTLBuffer] = []
        for _ in 0..<4 {
            guard let gate = context.device.makeBuffer(
                    length: expertCount * 4, options: .storageModeShared),
                let down = context.device.makeBuffer(
                    length: latentSize * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate batch-4 MoE buffers")
            }
            gateBuffers.append(gate)
            downBuffers.append(down)
        }
        let gateWeights = try weightBuffer("gate", data: weights.routed.gate)
        let downWeights = try weightBuffer("down", data: weights.routed.down)
        try gemv.encodeGEMV(
            weights: gateWeights,
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: gateBuffers[0], outputB: gateBuffers[1],
            outputC: gateBuffers[2], outputD: gateBuffers[3],
            rows: expertCount, columns: hidden, command: command)
        try gemv.encodeGEMV(
            weights: downWeights,
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: downBuffers[0], outputB: downBuffers[1],
            outputC: downBuffers[2], outputD: downBuffers[3],
            rows: latentSize, columns: hidden, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-4 MoE gate/down failed")
        var routings: [Mistral5NanoRouterResult] = []
        var latents: [[Float]] = []
        for index in 0..<4 {
            let gatePointer = gateBuffers[index].contents().bindMemory(
                to: Float.self, capacity: expertCount)
            let logits = Array(UnsafeBufferPointer(
                start: gatePointer, count: expertCount))
            routings.append(try Mistral5NanoRouterCPU.route(
                logits: logits, biases: weights.routed.routerBiases))
            let downPointer = downBuffers[index].contents().bindMemory(
                to: Float.self, capacity: latentSize)
            latents.append(Array(UnsafeBufferPointer(
                start: downPointer, count: latentSize)))
        }
        let providers = [recordA, recordB, recordC, recordD]
        var routedLatents: [[Float]] = []
        for index in 0..<4 {
            routedLatents.append(try routed.routedExperts(
                latent: latents[index], routing: routings[index],
                recordAt: providers[index]))
        }
        let shared = try sharedFFN.forward(
            inputs: ffnInputs, weights: weights.shared)
        return Mistral5NanoBatch4MoELocal(
            routing: routings, routedLatent: routedLatents,
            sharedHidden: shared)
    }

    private func weightBuffer(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache[key] { return cached }
        let buffer = try gemv.makeWeightBuffer(data)
        weightCache[key] = buffer
        return buffer
    }
}
