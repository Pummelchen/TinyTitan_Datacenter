import Core
import Foundation
import Transport

/// Two-request collective coordinator.
///
/// Each of the two `Mistral5NanoCollectives` views runs on its own request
/// thread. Matching all-reduce calls with inline-sized payloads are fused into
/// the transport's exact paired two-payload protocol. Larger payloads (notably
/// batched prefill embeddings) and all other collectives are executed in
/// deterministic slot order after both views arrive, so the ring sequence stays
/// identical on every rank without requiring two independent channel streams.
///
/// This is a batch-2 request prototype: the model kernels remain single-token,
/// while the transport work for the two requests is paired.
public final class Mistral5NanoPairedCoordinator: @unchecked Sendable {
    fileprivate enum Request {
        case allReduce(values: [Float], layer: Int, phase: Mistral5NanoReductionPhase)
        case allGatherQueries([Float])
        case gatherSparseStage(
            localCandidates: [Mistral5NanoIndexerCandidate],
            localQuery: [Float], topK: Int)
        case globalIndexerTopK([Mistral5NanoIndexerCandidate], topK: Int)
        case allGatherSparsePartials(Mistral5NanoSparsePartial)
        case allGatherLogits([Float])
        case globalArgmax([Float])
    }

    fileprivate enum Response {
        case floats([Float])
        case sparseStage(globalTopK: [Int], allQueries: [Float])
        case partials([Mistral5NanoSparsePartial])
        case integer(Int)
    }

    public static let defaultWaitTimeoutSeconds: TimeInterval = 30.0

    private let transport: BidirectionalRingTransport?
    private let underlying: any Mistral5NanoCollectives
    private let waitTimeoutSeconds: TimeInterval
    private let condition = NSCondition()
    private var pending: [Request?] = [nil, nil]
    private var results: [Response?] = [nil, nil]
    private var errors: [Error?] = [nil, nil]
    private var terminalError: Error?
    private var abandonedSlots: [Bool] = [false, false]

    public var rank: Int { underlying.rank }
    public var worldSize: Int { underlying.worldSize }

    public init(
        transport: BidirectionalRingTransport,
        timeoutSeconds: TimeInterval = Mistral5NanoPairedCoordinator.defaultWaitTimeoutSeconds
    ) {
        self.transport = transport
        self.underlying = Mistral5NanoRingCollectives(transport: transport)
        self.waitTimeoutSeconds = max(0.001, timeoutSeconds)
    }

    internal init(
        underlying: any Mistral5NanoCollectives,
        timeoutSeconds: TimeInterval = Mistral5NanoPairedCoordinator.defaultWaitTimeoutSeconds
    ) {
        self.transport = nil
        self.underlying = underlying
        self.waitTimeoutSeconds = max(0.001, timeoutSeconds)
    }

    /// Cancels any waiting or future paired collective operations on both views with `reason`
    /// (for example when one request thread throws before entering the next collective).
    public func cancel(reason: String = "paired collective cancelled") {
        failAll(with: Mistral5NanoMetalError.invalidBuffer(reason))
    }

    /// Marks `slot` (`0` or `1`) as abandoned when its worker thread exits early so the surviving
    /// peer slot immediately wakes and fails closed instead of hanging forever in `condition.wait()`.
    public func abandon(slot: Int, error: Error? = nil) {
        guard slot == 0 || slot == 1 else { return }
        let terminal = error ?? Mistral5NanoMetalError.invalidBuffer(
            "paired collective peer slot \(slot) abandoned")
        condition.lock()
        abandonedSlots[slot] = true
        if terminalError == nil {
            terminalError = terminal
        }
        pending[0] = nil
        pending[1] = nil
        condition.broadcast()
        condition.unlock()
    }

    private func failAll(with error: Error) {
        condition.lock()
        if terminalError == nil {
            terminalError = error
        }
        pending[0] = nil
        pending[1] = nil
        condition.broadcast()
        condition.unlock()
    }

    public func makeView(slot: Int) -> Mistral5NanoCollectives {
        precondition(slot == 0 || slot == 1, "paired view slot must be 0 or 1")
        return Mistral5NanoPairedView(coordinator: self, slot: slot)
    }

    fileprivate func execute(slot: Int, request: Request) throws -> Response {
        condition.lock()
        if let terminalError {
            condition.unlock()
            throw terminalError
        }
        if abandonedSlots[slot] || abandonedSlots[1 - slot] {
            let err = Mistral5NanoMetalError.invalidBuffer(
                "paired collective slot \(abandonedSlots[slot] ? slot : (1 - slot)) was abandoned")
            terminalError = err
            condition.unlock()
            throw err
        }
        if let other = pending[1 - slot] {
            let requests: [Request] = slot == 0 ? [request, other] : [other, request]
            pending[slot] = nil
            pending[1 - slot] = nil
            condition.unlock()
            do {
                let responses = try perform(requests)
                condition.lock()
                results[0] = responses[0]
                results[1] = responses[1]
                // The performing thread returns its own response directly;
                // leave only the peer's slot for that thread to consume.
                results[slot] = nil
                condition.broadcast()
                condition.unlock()
                return responses[slot]
            } catch {
                condition.lock()
                if terminalError == nil {
                    terminalError = error
                }
                errors[0] = error
                errors[1] = error
                errors[slot] = nil
                condition.broadcast()
                condition.unlock()
                throw error
            }
        } else {
            pending[slot] = request
            condition.broadcast()
            let deadline = Date().addingTimeInterval(waitTimeoutSeconds)
            while results[slot] == nil && errors[slot] == nil && terminalError == nil {
                if !condition.wait(until: deadline) {
                    if results[slot] == nil && errors[slot] == nil && terminalError == nil {
                        let timeoutErr = Mistral5NanoMetalError.invalidBuffer(
                            "paired collective timed out after \(waitTimeoutSeconds)s waiting for peer slot \(1 - slot)")
                        terminalError = timeoutErr
                        pending[slot] = nil
                        condition.broadcast()
                        condition.unlock()
                        throw timeoutErr
                    }
                    break
                }
            }
            let result = results[slot]
            let error = errors[slot] ?? terminalError
            results[slot] = nil
            errors[slot] = nil
            condition.unlock()
            if let error { throw error }
            guard let result else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "paired collective returned no result")
            }
            return result
        }
    }

    private func perform(_ requests: [Request]) throws -> [Response] {
        guard requests.count == 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired collective requires two requests")
        }
        switch (requests[0], requests[1]) {
        case let (.allReduce(a, layerA, phaseA), .allReduce(b, layerB, phaseB)):
            guard layerA == layerB, phaseA == phaseB else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "paired all-reduce requests are out of phase")
            }
            guard a.count == b.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "paired all-reduce payload sizes differ")
            }
            let skip = ProcessInfo.processInfo.environment[
                "TTDD_MISTRAL_SKIP_ALL_GATHER"] == "1"
                || (phaseA == .attention
                    && ProcessInfo.processInfo.environment[
                        "TTDD_MISTRAL_SKIP_ATTN_RING"] == "1")
                || (phaseA == .ffn
                    && ProcessInfo.processInfo.environment[
                        "TTDD_MISTRAL_SKIP_FFN_RING"] == "1")
            if skip {
                return [.floats(a), .floats(b)]
            }
            let pairDisabled = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_DISABLE_PAIR"] == "1"
            if !pairDisabled,
                let transport,
                BidirectionalRingTransport.supportsPairedAllReduce(count: a.count)
            {
                var first = a
                var second = b
                let flags = phaseA == .ffn
                    ? CausalEventFlags.ringPhaseMoE
                    : CausalEventFlags.ringPhaseAttn
                try first.withUnsafeMutableBytes { rawA in
                    try second.withUnsafeMutableBytes { rawB in
                        guard let pointerA = rawA.baseAddress,
                            let pointerB = rawB.baseAddress
                        else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "nil paired all-reduce buffer")
                        }
                        try transport.allReduceFP32Pair(
                            inPlaceA: pointerA.assumingMemoryBound(to: Float.self),
                            inPlaceB: pointerB.assumingMemoryBound(to: Float.self),
                            count: a.count,
                            layer: UInt8(clamping: layerA),
                            causalPhaseFlags: flags)
                    }
                }
                return [.floats(first), .floats(second)]
            }
            let first = try underlying.allReduce(a, layer: layerA, phase: phaseA)
            let second = try underlying.allReduce(b, layer: layerB, phase: phaseB)
            return [.floats(first), .floats(second)]
        case let (.allGatherQueries(a), .allGatherQueries(b)):
            return [
                .floats(try underlying.allGatherQueries(a)),
                .floats(try underlying.allGatherQueries(b)),
            ]
        case let (
            .gatherSparseStage(candidatesA, queryA, topKA),
            .gatherSparseStage(candidatesB, queryB, topKB)
        ):
            guard topKA == topKB else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "paired sparse-stage top-k differs")
            }
            let first = try underlying.gatherSparseStage(
                localCandidates: candidatesA, localQuery: queryA, topK: topKA)
            let second = try underlying.gatherSparseStage(
                localCandidates: candidatesB, localQuery: queryB, topK: topKB)
            return [
                .sparseStage(
                    globalTopK: first.globalTopK,
                    allQueries: first.allQueries),
                .sparseStage(
                    globalTopK: second.globalTopK,
                    allQueries: second.allQueries),
            ]
        case let (
            .globalIndexerTopK(candidatesA, topKA),
            .globalIndexerTopK(candidatesB, topKB)
        ):
            guard topKA == topKB else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "paired indexer top-k differs")
            }
            return [
                .floats(try underlying.globalIndexerTopK(
                    candidatesA, topK: topKA).map { Float($0) }),
                .floats(try underlying.globalIndexerTopK(
                    candidatesB, topK: topKB).map { Float($0) }),
            ]
        case let (.allGatherSparsePartials(a), .allGatherSparsePartials(b)):
            return [
                .partials(try underlying.allGatherSparsePartials(a)),
                .partials(try underlying.allGatherSparsePartials(b)),
            ]
        case let (.allGatherLogits(a), .allGatherLogits(b)):
            return [
                .floats(try underlying.allGatherLogits(a)),
                .floats(try underlying.allGatherLogits(b)),
            ]
        case let (.globalArgmax(a), .globalArgmax(b)):
            return [
                .integer(try underlying.globalArgmax(localLogits: a)),
                .integer(try underlying.globalArgmax(localLogits: b)),
            ]
        default:
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired requests have different collective kinds")
        }
    }
}

private final class Mistral5NanoPairedView: Mistral5NanoCollectives {
    private let coordinator: Mistral5NanoPairedCoordinator
    private let slot: Int

    init(coordinator: Mistral5NanoPairedCoordinator, slot: Int) {
        self.coordinator = coordinator
        self.slot = slot
    }

    deinit {
        coordinator.abandon(slot: slot)
    }

    var rank: Int { coordinator.rank }
    var worldSize: Int { coordinator.worldSize }

    func allReduce(
        _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
    ) throws -> [Float] {
        let response = try coordinator.execute(
            slot: slot, request: .allReduce(values: values, layer: layer, phase: phase))
        guard case let .floats(result) = response else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired all-reduce response type")
        }
        return result
    }

    func allGatherQueries(_ local: [Float]) throws -> [Float] {
        guard case let .floats(result) = try coordinator.execute(
            slot: slot, request: .allGatherQueries(local))
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired query-gather response type")
        }
        return result
    }

    func gatherSparseStage(
        localCandidates: [Mistral5NanoIndexerCandidate],
        localQuery: [Float], topK: Int
    ) throws -> (globalTopK: [Int], allQueries: [Float]) {
        guard case let .sparseStage(globalTopK, allQueries) = try coordinator.execute(
            slot: slot,
            request: .gatherSparseStage(
                localCandidates: localCandidates, localQuery: localQuery, topK: topK))
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired sparse-stage response type")
        }
        return (globalTopK, allQueries)
    }

    func globalIndexerTopK(
        _ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int
    ) throws -> [Int] {
        guard case let .floats(result) = try coordinator.execute(
            slot: slot,
            request: .globalIndexerTopK(localCandidates, topK: topK))
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired indexer response type")
        }
        return result.map(Int.init)
    }

    func allGatherSparsePartials(
        _ local: Mistral5NanoSparsePartial
    ) throws -> [Mistral5NanoSparsePartial] {
        guard case let .partials(result) = try coordinator.execute(
            slot: slot, request: .allGatherSparsePartials(local))
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired partial-gather response type")
        }
        return result
    }

    func allGatherLogits(_ local: [Float]) throws -> [Float] {
        guard case let .floats(result) = try coordinator.execute(
            slot: slot, request: .allGatherLogits(local))
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired logits-gather response type")
        }
        return result
    }

    func globalArgmax(localLogits: [Float]) throws -> Int {
        guard case let .integer(result) = try coordinator.execute(
            slot: slot, request: .globalArgmax(localLogits))
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired argmax response type")
        }
        return result
    }
}
