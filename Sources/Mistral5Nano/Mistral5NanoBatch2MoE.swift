import Foundation
import Metal
import MetalBackend
import Package

/// Local batch-2 MoE stage. Gate/down projections and the shared clamped FFN
/// are batched across two token positions; routed experts are still dispatched
/// once per position because their expert sets differ.
public final class Mistral5NanoBatch2PendingExperts: @unchecked Sendable {
    private let group = DispatchGroup()
    private let lock = NSLock()
    private var resultA: [Float]?
    private var resultB: [Float]?
    private var failure: Error?

    fileprivate init() { group.enter() }

    fileprivate func complete(_ outcome: Result<([Float], [Float]), Error>) {
        lock.lock()
        switch outcome {
        case .success(let value):
            resultA = value.0
            resultB = value.1
        case .failure(let error): failure = error
        }
        lock.unlock()
        group.leave()
    }

    public func wait() throws -> (a: [Float], b: [Float]) {
        group.wait()
        lock.lock()
        let error = failure
        let a = resultA
        let b = resultB
        lock.unlock()
        if let error { throw error }
        guard let a, let b else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "pending batch2 routed experts produced no result")
        }
        return (a, b)
    }
}

public struct Mistral5NanoBatch2MoERouting: Sendable {
    public let routingA: Mistral5NanoRouterResult
    public let routingB: Mistral5NanoRouterResult
}

public final class Mistral5NanoBatch2MoEPendingDown: @unchecked Sendable {
    let command: MTLCommandBuffer
    let downA: MTLBuffer
    let downB: MTLBuffer

    init(command: MTLCommandBuffer, downA: MTLBuffer, downB: MTLBuffer) {
        self.command = command
        self.downA = downA
        self.downB = downB
    }
}

public struct Mistral5NanoBatch2MoEPrepared: Sendable {
    public let routingA: Mistral5NanoRouterResult
    public let routingB: Mistral5NanoRouterResult
    public let latentA: [Float]
    public let latentB: [Float]
}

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

    /// Gate-only preparation: the caller starts down asynchronously and then
    /// overlaps expert fetching/matmuls with batch2 attention.
    public func prepareGate(
        weights: Mistral5NanoMoEFFNWeights,
        shortcutA: [Float], shortcutB: [Float]
    ) throws -> Mistral5NanoBatch2MoERouting {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard shortcutA.count == hidden, shortcutB.count == hidden,
            let command = context.commandQueue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-2 MoE gate input shape mismatch")
        }
        let inputABuffer = try gemv.makeFloatBuffer(shortcutA)
        let inputBBuffer = try gemv.makeFloatBuffer(shortcutB)
        guard let gateA = context.device.makeBuffer(
                length: expertCount * 4, options: .storageModeShared),
            let gateB = context.device.makeBuffer(
                length: expertCount * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-2 MoE gate buffers")
        }
        let gateWeights = try weightBuffer("gate", data: weights.routed.gate)
        try gemv.encodeGEMV(
            weights: gateWeights, inputA: inputABuffer, inputB: inputBBuffer,
            outputA: gateA, outputB: gateB,
            rows: expertCount, columns: hidden, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-2 MoE gate failed")
        let pointerA = gateA.contents().bindMemory(to: Float.self, capacity: expertCount)
        let pointerB = gateB.contents().bindMemory(to: Float.self, capacity: expertCount)
        let routingA = try Mistral5NanoRouterCPU.route(
            logits: Array(UnsafeBufferPointer(start: pointerA, count: expertCount)),
            biases: weights.routed.routerBiases)
        let routingB = try Mistral5NanoRouterCPU.route(
            logits: Array(UnsafeBufferPointer(start: pointerB, count: expertCount)),
            biases: weights.routed.routerBiases)
        return Mistral5NanoBatch2MoERouting(
            routingA: routingA, routingB: routingB)
    }

    public func startDown(
        weights: Mistral5NanoMoEFFNWeights,
        shortcutA: [Float], shortcutB: [Float]
    ) throws -> Mistral5NanoBatch2MoEPendingDown {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        guard shortcutA.count == hidden, shortcutB.count == hidden,
            let command = context.specCommandQueue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-2 MoE down input shape mismatch")
        }
        let inputABuffer = try gemv.makeFloatBuffer(shortcutA)
        let inputBBuffer = try gemv.makeFloatBuffer(shortcutB)
        guard let downA = context.device.makeBuffer(
                length: latentSize * 4, options: .storageModeShared),
            let downB = context.device.makeBuffer(
                length: latentSize * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-2 MoE down buffers")
        }
        let downWeights = try weightBuffer("down", data: weights.routed.down)
        try gemv.encodeGEMV(
            weights: downWeights, inputA: inputABuffer, inputB: inputBBuffer,
            outputA: downA, outputB: downB,
            rows: latentSize, columns: hidden, command: command)
        command.commit()
        return Mistral5NanoBatch2MoEPendingDown(
            command: command, downA: downA, downB: downB)
    }

    /// Compute both gate/down projections and routes; lets the caller start
    /// expert prefetches while batch2 attention runs.
    public func prepare(
        weights: Mistral5NanoMoEFFNWeights,
        shortcutA: [Float], shortcutB: [Float]
    ) throws -> Mistral5NanoBatch2MoEPrepared {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let latentSize = Mistral5NanoModelGeometry.expertLatentSize
        guard shortcutA.count == hidden, shortcutB.count == hidden,
            let command = context.commandQueue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-2 MoE prepare input shape mismatch")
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
                "cannot allocate batch-2 MoE prepare buffers")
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
            command, context: context, failure: "batch-2 MoE prepare failed")
        let gatePointerA = gateA.contents().bindMemory(to: Float.self, capacity: expertCount)
        let gatePointerB = gateB.contents().bindMemory(to: Float.self, capacity: expertCount)
        let routingA = try Mistral5NanoRouterCPU.route(
            logits: Array(UnsafeBufferPointer(start: gatePointerA, count: expertCount)),
            biases: weights.routed.routerBiases)
        let routingB = try Mistral5NanoRouterCPU.route(
            logits: Array(UnsafeBufferPointer(start: gatePointerB, count: expertCount)),
            biases: weights.routed.routerBiases)
        let downPointerA = downA.contents().bindMemory(to: Float.self, capacity: latentSize)
        let downPointerB = downB.contents().bindMemory(to: Float.self, capacity: latentSize)
        return Mistral5NanoBatch2MoEPrepared(
            routingA: routingA, routingB: routingB,
            latentA: Array(UnsafeBufferPointer(start: downPointerA, count: latentSize)),
            latentB: Array(UnsafeBufferPointer(start: downPointerB, count: latentSize)))
    }

    public func startRoutedExperts(
        routing: Mistral5NanoBatch2MoERouting,
        down: Mistral5NanoBatch2MoEPendingDown,
        recordsA: @escaping () throws -> [Data],
        recordsB: @escaping () throws -> [Data]
    ) -> Mistral5NanoBatch2PendingExperts {
        let pending = Mistral5NanoBatch2PendingExperts()
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            do {
                down.command.waitUntilCompleted()
                guard down.command.status == .completed else {
                    throw Mistral5NanoMetalError.commandFailed(
                        down.command.error?.localizedDescription
                            ?? "batch2 MoE down command failed")
                }
                let latentSize = Mistral5NanoModelGeometry.expertLatentSize
                let pointerA = down.downA.contents().bindMemory(
                    to: Float.self, capacity: latentSize)
                let pointerB = down.downB.contents().bindMemory(
                    to: Float.self, capacity: latentSize)
                let latentA = Array(UnsafeBufferPointer(
                    start: pointerA, count: latentSize))
                let latentB = Array(UnsafeBufferPointer(
                    start: pointerB, count: latentSize))
                let a = try self.routed.routedExperts(
                    latent: latentA, routing: routing.routingA,
                    records: try recordsA(), useEventWait: false)
                let b = try self.routed.routedExperts(
                    latent: latentB, routing: routing.routingB,
                    records: try recordsB(), useEventWait: false)
                pending.complete(.success((a, b)))
            } catch {
                pending.complete(.failure(error))
            }
        }
        return pending
    }

    public func localWithPending(
        ffnInputA: [Float], ffnInputB: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        routing: Mistral5NanoBatch2MoERouting,
        pending: Mistral5NanoBatch2PendingExperts
    ) throws -> LocalResult {
        let routed = try pending.wait()
        let shared = try sharedFFN.forward(
            inputA: ffnInputA, inputB: ffnInputB, weights: weights.shared)
        return LocalResult(
            routingA: routing.routingA, routingB: routing.routingB,
            routedLatentA: routed.a, routedLatentB: routed.b,
            sharedHiddenA: shared.a, sharedHiddenB: shared.b)
    }

    public func startRoutedExperts(
        prepared: Mistral5NanoBatch2MoEPrepared,
        recordsA: @escaping () throws -> [Data],
        recordsB: @escaping () throws -> [Data]
    ) -> Mistral5NanoBatch2PendingExperts {
        let pending = Mistral5NanoBatch2PendingExperts()
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            do {
                let a = try self.routed.routedExperts(
                    latent: prepared.latentA, routing: prepared.routingA,
                    records: try recordsA(), useEventWait: false)
                let b = try self.routed.routedExperts(
                    latent: prepared.latentB, routing: prepared.routingB,
                    records: try recordsB(), useEventWait: false)
                pending.complete(.success((a, b)))
            } catch {
                pending.complete(.failure(error))
            }
        }
        return pending
    }

    public func localWithPending(
        ffnInputA: [Float], ffnInputB: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        prepared: Mistral5NanoBatch2MoEPrepared,
        pending: Mistral5NanoBatch2PendingExperts
    ) throws -> LocalResult {
        let routed = try pending.wait()
        let shared = try sharedFFN.forward(
            inputA: ffnInputA, inputB: ffnInputB, weights: weights.shared)
        return LocalResult(
            routingA: prepared.routingA, routingB: prepared.routingB,
            routedLatentA: routed.a, routedLatentB: routed.b,
            sharedHiddenA: shared.a, sharedHiddenB: shared.b)
    }

    public func localPrepared(
        ffnInputA: [Float], ffnInputB: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        prepared: Mistral5NanoBatch2MoEPrepared,
        recordsA: [Data], recordsB: [Data]
    ) throws -> LocalResult {
        let routedLatentA = try routed.routedExperts(
            latent: prepared.latentA, routing: prepared.routingA,
            records: recordsA)
        let routedLatentB = try routed.routedExperts(
            latent: prepared.latentB, routing: prepared.routingB,
            records: recordsB)
        let shared = try sharedFFN.forward(
            inputA: ffnInputA, inputB: ffnInputB, weights: weights.shared)
        return LocalResult(
            routingA: prepared.routingA, routingB: prepared.routingB,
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
