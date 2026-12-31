import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoBatch8MoEPrepared: Sendable {
    public let routing: [Mistral5NanoRouterResult]
    public let latent: [[Float]]
}

public final class Mistral5NanoBatch8PendingExperts: @unchecked Sendable {
    private let group = DispatchGroup()
    private let lock = NSLock()
    private var results: [[Float]]?
    private var failure: Error?

    fileprivate init() { group.enter() }

    fileprivate func complete(_ outcome: Result<[[Float]], Error>) {
        lock.lock()
        switch outcome {
        case .success(let value): results = value
        case .failure(let error): failure = error
        }
        lock.unlock()
        group.leave()
    }

    public func wait() throws -> [[Float]] {
        group.wait()
        lock.lock()
        let error = failure
        let value = results
        lock.unlock()
        if let error { throw error }
        guard let value else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "pending batch8 routed experts produced no result")
        }
        return value
    }
}

public struct Mistral5NanoBatch8MoELocal: Sendable {
    public let routing: [Mistral5NanoRouterResult]
    public let routedLatent: [[Float]]
    public let sharedHidden: [[Float]]
}

private final class Mistral5NanoBatch8ExpertWork: @unchecked Sendable {
    let body: () throws -> [[Float]]

    init(_ body: @escaping () throws -> [[Float]]) {
        self.body = body
    }
}

/// Local batch-8 MoE stage: gate/down and shared FFN are batched across eight
/// positions; routed experts remain per-position.
public final class Mistral5NanoMoEFFNBatch8 {
    private let context: MetalContext
    private let gemv: Mistral5NanoBatch8GEMV
    private let routed: Mistral5NanoRoutedMoE
    private let sharedFFN: Mistral5NanoClampedFFNBatch8
    private var weightCache: [String: MTLBuffer] = [:]
    private var inputScratch: [MTLBuffer] = []
    private var gateScratch: [MTLBuffer] = []
    private var downScratch: [MTLBuffer] = []

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.gemv = try Mistral5NanoBatch8GEMV(context: resolved)
        self.routed = try Mistral5NanoRoutedMoE(context: resolved)
        self.sharedFFN = try Mistral5NanoClampedFFNBatch8(context: resolved)
    }

    private func ensureScratch() throws {
        if inputScratch.count == 8 { return }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        var inputs: [MTLBuffer] = []
        var gates: [MTLBuffer] = []
        var downs: [MTLBuffer] = []
        for _ in 0..<8 {
            guard let input = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared),
                let gate = context.device.makeBuffer(
                    length: expertCount * 4, options: .storageModeShared),
                let down = context.device.makeBuffer(
                    length: latentSize * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate persistent batch-8 MoE scratch")
            }
            inputs.append(input)
            gates.append(gate)
            downs.append(down)
        }
        inputScratch = inputs
        gateScratch = gates
        downScratch = downs
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        _ = values.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, values.count * 4)
        }
    }

    public func prepare(
        shortcuts: [[Float]], weights: Mistral5NanoMoEFFNWeights
    ) throws -> Mistral5NanoBatch8MoEPrepared {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        guard shortcuts.count == 8,
            shortcuts.allSatisfy({ $0.count == hidden })
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid batch-8 MoE shortcut shape")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch-8 MoE prepare command")
        }
        try ensureScratch()
        let inputBuffers = inputScratch
        let gateBuffers = gateScratch
        let downBuffers = downScratch
        for index in 0..<8 { upload(shortcuts[index], into: inputBuffers[index]) }
        try gemv.encodeGEMV(
            weights: try weightBuffer("gate", data: weights.routed.gate),
            inputs: inputBuffers, outputs: gateBuffers,
            rows: expertCount, columns: hidden, command: command)
        try gemv.encodeGEMV(
            weights: try weightBuffer("down", data: weights.routed.down),
            inputs: inputBuffers, outputs: downBuffers,
            rows: latentSize, columns: hidden, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-8 MoE prepare failed")
        var routings: [Mistral5NanoRouterResult] = []
        var latents: [[Float]] = []
        for index in 0..<8 {
            let gatePointer = gateBuffers[index].contents().bindMemory(
                to: Float.self, capacity: expertCount)
            routings.append(try Mistral5NanoRouterCPU.route(
                logits: Array(UnsafeBufferPointer(
                    start: gatePointer, count: expertCount)),
                biases: weights.routed.routerBiases))
            let downPointer = downBuffers[index].contents().bindMemory(
                to: Float.self, capacity: latentSize)
            latents.append(Array(UnsafeBufferPointer(
                start: downPointer, count: latentSize)))
        }
        return Mistral5NanoBatch8MoEPrepared(routing: routings, latent: latents)
    }

    public func startRoutedExperts(
        prepared: Mistral5NanoBatch8MoEPrepared,
        records: [() throws -> [Data]]
    ) -> Mistral5NanoBatch8PendingExperts {
        let pending = Mistral5NanoBatch8PendingExperts()
        let work = Mistral5NanoBatch8ExpertWork { [routed] in
            var values: [[Float]] = []
            for index in 0..<8 {
                let expertRecords = try records[index]()
                values.append(try routed.routedExperts(
                    latent: prepared.latent[index],
                    routing: prepared.routing[index],
                    records: expertRecords, useEventWait: false))
            }
            return values
        }
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                pending.complete(.success(try work.body()))
            } catch {
                pending.complete(.failure(error))
            }
        }
        return pending
    }

    public func localWithPending(
        ffnInputs: [[Float]], weights: Mistral5NanoMoEFFNWeights,
        prepared: Mistral5NanoBatch8MoEPrepared,
        pending: Mistral5NanoBatch8PendingExperts
    ) throws -> Mistral5NanoBatch8MoELocal {
        let routed = try pending.wait()
        let shared = try sharedFFN.forward(
            inputs: ffnInputs, weights: weights.shared)
        return Mistral5NanoBatch8MoELocal(
            routing: prepared.routing, routedLatent: routed,
            sharedHidden: shared)
    }

    public func local(
        ffnInputs: [[Float]], shortcuts: [[Float]],
        weights: Mistral5NanoMoEFFNWeights,
        records: [Mistral5NanoExpertRecordProvider]
    ) throws -> Mistral5NanoBatch8MoELocal {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        guard ffnInputs.count == 8, shortcuts.count == 8,
            records.count == 8,
            ffnInputs.allSatisfy({ $0.count == hidden }),
            shortcuts.allSatisfy({ $0.count == hidden })
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid batch-8 MoE shape")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot create batch-8 MoE command")
        }
        try ensureScratch()
        let inputBuffers = inputScratch
        let gateBuffers = gateScratch
        let downBuffers = downScratch
        for index in 0..<8 { upload(shortcuts[index], into: inputBuffers[index]) }
        let gateWeights = try weightBuffer("gate", data: weights.routed.gate)
        let downWeights = try weightBuffer("down", data: weights.routed.down)
        try gemv.encodeGEMV(
            weights: gateWeights, inputs: inputBuffers, outputs: gateBuffers,
            rows: expertCount, columns: hidden, command: command)
        try gemv.encodeGEMV(
            weights: downWeights, inputs: inputBuffers, outputs: downBuffers,
            rows: latentSize, columns: hidden, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-8 MoE gate/down failed")
        var routings: [Mistral5NanoRouterResult] = []
        var latents: [[Float]] = []
        for index in 0..<8 {
            let gatePointer = gateBuffers[index].contents().bindMemory(
                to: Float.self, capacity: expertCount)
            routings.append(try Mistral5NanoRouterCPU.route(
                logits: Array(UnsafeBufferPointer(
                    start: gatePointer, count: expertCount)),
                biases: weights.routed.routerBiases))
            let downPointer = downBuffers[index].contents().bindMemory(
                to: Float.self, capacity: latentSize)
            latents.append(Array(UnsafeBufferPointer(
                start: downPointer, count: latentSize)))
        }
        var routedLatents: [[Float]] = []
        for index in 0..<8 {
            routedLatents.append(try routed.routedExperts(
                latent: latents[index], routing: routings[index],
                recordAt: records[index]))
        }
        let shared = try sharedFFN.forward(
            inputs: ffnInputs, weights: weights.shared)
        return Mistral5NanoBatch8MoELocal(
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
