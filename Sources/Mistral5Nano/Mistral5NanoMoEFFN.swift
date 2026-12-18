import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoMoEFFNWeights: Sendable {
    public let routed: Mistral5NanoRoutedMoEWeights
    public let shared: Mistral5NanoClampedFFNWeights

    public init(
        routed: Mistral5NanoRoutedMoEWeights,
        shared: Mistral5NanoClampedFFNWeights
    ) {
        self.routed = routed
        self.shared = shared
    }
}

public struct Mistral5NanoMoEFFNLocal: Sendable {
    public let routing: Mistral5NanoRouterResult
    public let routedLatent: [Float]
    public let sharedHidden: [Float]
}

public struct Mistral5NanoMoEPendingDown: @unchecked Sendable {
    fileprivate let command: MTLCommandBuffer
    fileprivate let buffer: MTLBuffer
}

public final class Mistral5NanoPendingExperts: @unchecked Sendable {
    fileprivate let group = DispatchGroup()
    private let lock = NSLock()
    private var result: [Float]?
    private var failure: Error?

    fileprivate init() {
        group.enter()
    }

    fileprivate func complete(_ outcome: Result<[Float], Error>) {
        lock.lock()
        switch outcome {
        case .success(let value): result = value
        case .failure(let error): failure = error
        }
        lock.unlock()
        group.leave()
    }

    public func wait() throws -> [Float] {
        group.wait()
        lock.lock()
        let error = failure
        let value = result
        lock.unlock()
        if let error { throw error }
        guard let value else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "pending routed experts produced no result")
        }
        return value
    }
}

private final class Mistral5NanoExpertWork: @unchecked Sendable {
    let body: () throws -> [Float]

    init(_ body: @escaping () throws -> [Float]) {
        self.body = body
    }
}

/// Shared + routed MoE FFN for one rank.
///
/// `local` produces the channel-sliced routed latent partial and the shared
/// hidden partial. Callers reduce both across ranks, then call `finish` to
/// normalize/project the routed latent and add the shared hidden vector.
public final class Mistral5NanoMoEFFN {
    private let context: MetalContext
    private let routed: Mistral5NanoRoutedMoE
    private let shared: Mistral5NanoClampedFFN
    private let downQueue: MTLCommandQueue

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        guard let downQueue = resolved.device.makeCommandQueue() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create the MoE down command queue")
        }
        self.context = resolved
        self.routed = try Mistral5NanoRoutedMoE(context: resolved)
        self.shared = try Mistral5NanoClampedFFN(context: resolved)
        self.downQueue = downQueue
    }

    public func startDown(
        weights: Mistral5NanoMoEFFNWeights, shortcut: [Float]
    ) throws -> Mistral5NanoMoEPendingDown {
        guard let command = context.specCommandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate early MoE down command")
        }
        let buffer = try routed.encodeDown(
            weights: weights.routed, input: shortcut, command: command)
        command.commit()
        return Mistral5NanoMoEPendingDown(command: command, buffer: buffer)
    }

    public func startRoutedWork(
        weights: Mistral5NanoMoEFFNWeights,
        shortcut: [Float],
        recordAt: @escaping Mistral5NanoExpertRecordProvider
    ) -> Mistral5NanoPendingExperts {
        let pending = Mistral5NanoPendingExperts()
        let work = Mistral5NanoExpertWork { [self] in
            guard let gateCommand = context.specCommandQueue.makeCommandBuffer()
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate background MoE gate command")
            }
            let gateBuffer = try routed.encodeGate(
                weights: weights.routed, shortcut: shortcut,
                command: gateCommand)
            guard let downCommand = downQueue.makeCommandBuffer() else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate background MoE down command")
            }
            let downBuffer = try routed.encodeDown(
                weights: weights.routed, input: shortcut,
                command: downCommand)
            gateCommand.commit()
            downCommand.commit()
            gateCommand.waitUntilCompleted()
            guard gateCommand.status == .completed else {
                throw Mistral5NanoMetalError.commandFailed(
                    gateCommand.error?.localizedDescription
                        ?? "background MoE gate command failed")
            }
            let routing = try routed.routing(
                gateBuffer: gateBuffer, weights: weights.routed)
            let prefetch = Mistral5NanoExpertPrefetch()
            prefetch.start(ids: routing.expertIDs, recordAt: recordAt)
            downCommand.waitUntilCompleted()
            guard downCommand.status == .completed else {
                throw Mistral5NanoMetalError.commandFailed(
                    downCommand.error?.localizedDescription
                        ?? "background MoE down command failed")
            }
            let latent = readFloats(
                downBuffer,
                count: Mistral5NanoModelGeometry.expertLatentSize)
            let records = try prefetch.wait()
            return try routed.routedExperts(
                latent: latent, routing: routing, records: records,
                useEventWait: false)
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

    public func startRoutedExperts(
        weights: Mistral5NanoMoEFFNWeights,
        routing: Mistral5NanoRouterResult,
        records: @escaping () throws -> [Data],
        down: Mistral5NanoMoEPendingDown
    ) -> Mistral5NanoPendingExperts {
        let pending = Mistral5NanoPendingExperts()
        let work = Mistral5NanoExpertWork { [self] in
            down.command.waitUntilCompleted()
            guard down.command.status == .completed else {
                throw Mistral5NanoMetalError.commandFailed(
                    down.command.error?.localizedDescription
                        ?? "background MoE down command failed")
            }
            let latent = readFloats(
                down.buffer,
                count: Mistral5NanoModelGeometry.expertLatentSize)
            let expertRecords = try records()
            return try routed.routedExperts(
                latent: latent, routing: routing, records: expertRecords,
                useEventWait: false)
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

    public func local(
        ffnInput: [Float], shortcut: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        recordAt: Mistral5NanoExpertRecordProvider
    ) throws -> Mistral5NanoMoEFFNLocal {
        let command = try routed.makeCommandBuffer()
        let gateAndLatent = try routed.encodeRouteAndDown(
            weights: weights.routed, shortcut: shortcut, command: command)
        let sharedBuffer = try shared.encodeForward(
            input: ffnInput, weights: weights.shared, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "MoE local command failed")
        }
        let routing = try routed.routing(
            gateBuffer: gateAndLatent.gate, weights: weights.routed)
        let latent = readFloats(
            gateAndLatent.down,
            count: Mistral5NanoModelGeometry.expertLatentSize)
        let sharedHidden = readFloats(
            sharedBuffer,
            count: Mistral5NanoModelGeometry.hiddenSize)
        let routedLatent = try routed.routedExperts(
            latent: latent, routing: routing, recordAt: recordAt)
        return Mistral5NanoMoEFFNLocal(
            routing: routing, routedLatent: routedLatent,
            sharedHidden: sharedHidden)
    }

    public func routing(
        weights: Mistral5NanoMoEFFNWeights, shortcut: [Float]
    ) throws -> Mistral5NanoRouterResult {
        try routed.route(weights: weights.routed, shortcut: shortcut)
    }

    public func finish(
        routedLatentReduced: [Float], sharedHidden: [Float],
        weights: Mistral5NanoMoEFFNWeights
    ) throws -> [Float] {
        let routedHidden = try routed.normAndUp(
            weights: weights.routed, latent: routedLatentReduced)
        guard routedHidden.count == sharedHidden.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "routed and shared hidden outputs differ")
        }
        return zip(routedHidden, sharedHidden).map { $0 + $1 }
    }

    public func forward(
        ffnInput: [Float], shortcut: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        recordAt: Mistral5NanoExpertRecordProvider,
        allReduceLatent: ([Float]) throws -> [Float],
        allReduceHidden: ([Float]) throws -> [Float]
    ) throws -> [Float] {
        let local = try local(
            ffnInput: ffnInput, shortcut: shortcut,
            weights: weights, recordAt: recordAt)
        let reducedLatent = try allReduceLatent(local.routedLatent)
        let reducedShared = try allReduceHidden(local.sharedHidden)
        return try finish(
            routedLatentReduced: reducedLatent,
            sharedHidden: reducedShared, weights: weights)
    }

    public func forwardCombined(
        ffnInput: [Float], shortcut: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        recordAt: Mistral5NanoExpertRecordProvider,
        allReduce: ([Float]) throws -> [Float]
    ) throws -> [Float] {
        let local = try local(
            ffnInput: ffnInput, shortcut: shortcut,
            weights: weights, recordAt: recordAt)
        let combined = local.routedLatent + local.sharedHidden
        let reduced = try allReduce(combined)
        let latentCount = local.routedLatent.count
        guard reduced.count == combined.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "combined MoE all-reduce changed the payload size")
        }
        return try finish(
            routedLatentReduced: Array(reduced[..<latentCount]),
            sharedHidden: Array(reduced[latentCount...]),
            weights: weights)
    }

    public func forwardCombined(
        ffnInput: [Float], shortcut: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        routing: Mistral5NanoRouterResult,
        records: () throws -> [Data],
        allReduce: ([Float]) throws -> [Float]
    ) throws -> [Float] {
        let command = try routed.makeCommandBuffer()
        let downBuffer = try routed.encodeDown(
            weights: weights.routed, input: shortcut, command: command)
        let sharedBuffer = try shared.encodeForward(
            input: ffnInput, weights: weights.shared, command: command)
        command.commit()
        let expertRecords: [Data]
        do {
            expertRecords = try records()
        } catch {
            command.waitUntilCompleted()
            throw error
        }
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "prefetched MoE command failed")
        }
        let latent = readFloats(
            downBuffer,
            count: Mistral5NanoModelGeometry.expertLatentSize)
        let sharedHidden = readFloats(
            sharedBuffer, count: Mistral5NanoModelGeometry.hiddenSize)
        let routedLatent = try routed.routedExperts(
            latent: latent, routing: routing, records: expertRecords)
        let combined = routedLatent + sharedHidden
        let reduced = try allReduce(combined)
        let latentCount = routedLatent.count
        guard reduced.count == combined.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "combined MoE all-reduce changed the payload size")
        }
        return try finish(
            routedLatentReduced: Array(reduced[..<latentCount]),
            sharedHidden: Array(reduced[latentCount...]),
            weights: weights)
    }

    public func forwardCombined(
        ffnInput: [Float], shortcut: [Float],
        weights: Mistral5NanoMoEFFNWeights,
        experts: Mistral5NanoPendingExperts,
        allReduce: ([Float]) throws -> [Float]
    ) throws -> [Float] {
        let sharedCommand = try routed.makeCommandBuffer()
        let sharedBuffer = try shared.encodeForward(
            input: ffnInput, weights: weights.shared, command: sharedCommand)
        sharedCommand.commit()
        let routedLatent: [Float]
        do {
            routedLatent = try experts.wait()
        } catch {
            sharedCommand.waitUntilCompleted()
            throw error
        }
        sharedCommand.waitUntilCompleted()
        guard sharedCommand.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                sharedCommand.error?.localizedDescription
                    ?? "overlapped shared FFN command failed")
        }
        let sharedHidden = readFloats(
            sharedBuffer, count: Mistral5NanoModelGeometry.hiddenSize)
        let combined = routedLatent + sharedHidden
        let reduced = try allReduce(combined)
        let latentCount = routedLatent.count
        guard reduced.count == combined.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "combined MoE all-reduce changed the payload size")
        }
        return try finish(
            routedLatentReduced: Array(reduced[..<latentCount]),
            sharedHidden: Array(reduced[latentCount...]),
            weights: weights)
    }

    private func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(
            to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
